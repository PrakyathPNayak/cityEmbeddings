# Embedding generation on city names

> **Note on formats.** This Markdown file is the agent-readable version: it contains every fact, formula and table in the paper and is meant to be read, searched and updated by software agents. The LaTeX source (`docs/paper.tex`, compiled to `docs/paper.pdf`) is the human-readable version for evaluators.

## Abstract

Given task was to generate embeddings on cities such that:

1. they fall in the same word space as some other embedding model's, and
2. the embedding should fall on such a point that it accurately resembles the general consensus about that city.

I tried to solve this by using a few methods well known in machine learning and a few small experiments to see if they work better or worse. Everything reported in this paper was also verified by me.

## 1. Introduction

A word-embedding model maps every word to a fixed-length vector in a geometric space where proximity approximates semantic similarity. The task here is to place a **city** into such a space: to produce one vector per city that can be compared directly with ordinary words. For example, a vector for Detroit should be close to *ford*, *automotive*, *bankruptcy*, *funk*; a query like *casino gambling* should retrieve Las Vegas, Macau and Reno. The two requirements are:

1. **Space membership**: the city vector must live in the same space as an existing word embedding model so that a plain dot product with any word vector is meaningful.
2. **Meaning**: the vector must land where the general consensus about that city lies, not merely where its name token happens to appear.

I found the second requirement harder than it sounds. There is no supervised label for "what a city means". A city has many facets (history, economy, culture, climate, function), the facets differ in importance, and the natural target (the city-name vector already present in the embedding space) is frequently wrong or missing. Word2vec and GloVe place `kyoto` next to *protocol, emissions, treaty* (the climate conference), not *temple, shrine, geisha*; ambiguous names such as `nice`, `bath` or `mobile` collide with ordinary English words; some cities have no name vector at all.

**The naive approach and why it fails.** My first idea was simple: I took a general description of the city (for example its encyclopedic introduction), removed stop words, looked up the vectors of the remaining words and averaged them to obtain the centroid. This is the standard bag-of-words document embedding, and I found it a poor estimate here for several reasons:

- A short general description does not contain enough distinctive detail to characterize a city; what it does contain is mostly shared, generic vocabulary.
- A plain average is dominated by directions every word has in common (the mean word-vector direction) rather than by what is distinctive about this city.
- Common words appear in every city's description, so their contributions drown out the few words that actually identify the city.
- The raw description can leak the city's name or location ("Parisian", "in France"), letting a trivial pattern do the work instead of meaning.
- Evaluating "consensus about a city" needs an independent ground truth, which the naive setup does not provide.

This paper therefore describes a complete pipeline: real public data collection, processing with masking, turning numeric attributes into words, a set of untrained and trained embedding methods, two independent meaning benchmarks with a fixed dev/test split, and ablations showing which data and methods actually help. The winning method, **WordFit**, is untrained: instead of averaging word vectors it solves for the vector whose dot products with ordinary words reproduce each word's *distinctiveness* for that city. Combined with a small weight on the city-name vector (`WordFit + name`) it reaches a meaning score of 0.827 in ConceptNet Numberbatch space, against 0.797 for the city name's own vector and 0.5 for chance.

![From raw data to a scored city vector](figures/pipeline.png)

## 2. How to use

Requirements: Python 3.12, the packages in `pyproject.toml`, and ~3.2 GB of downloads. `./run.sh` records the complete pipeline; every collector is resumable.

```bash
# Full pipeline (downloads ~3.2 GB; API throttling makes collection take hours)
./run.sh

# Nearest everyday words to a city (needs the built model; see Section 7)
.venv/bin/python src/cityvec.py words Detroit
.venv/bin/python src/cityvec.py words Kyoto --evidence   # ignore the name vector

# Nearest cities to any words
.venv/bin/python src/cityvec.py cities casino gambling
```

Python API:

```python
from cityvec import CityVec
m = CityVec()
v = m.embed({"landmarks": "...", "reviews": "...", "traffic": "...", "about": "..."}, name="Kyoto")
v @ m.vec("temple")
```

- `embed` accepts any subset of the evidence groups `landmarks`, `reviews`, `traffic`, `about`, `food`, `economy`, `safety`, `culture`, `w_lead`, `w_history`, `w_culture`, `w_economy`, `w_climate`, `w_traffic`.
- The returned vector is a unit vector in ConceptNet Numberbatch space. Compare it with any word vector by dot product.
- `name=` adds `0.5 ×` the city-name vector; leave it out (or use the `evidence_only` vectors that `cityvec.py build` writes / `--evidence`) when the name's vector is known to be misleading.
- Texts should be masked only when testing the method; in production leave all text in.
- Numbers are not passed to `embed`; they enter through `methods.verbalise` and `src/census.py` (see Section 4.1).

## 3. Data collection

I didn't want to generate synthetic data: it would have taken me a bit too long, and I was worried that the assumptions I would have to make to generate it might be too biased. Hence, I took data from real datasets so that I could also face problems that only appear when you use real data, which is often a bit more chaotic and noisy. All these datasets were looked up using LLM agents: I gave the same prompt to a few free, web-based AI services, took the dataset names from those answers, and cherry-picked the ones I thought would fit better here. All sources are public and resolve to one record per city. The universe is every GeoNames place with population ≥ 100,000 (excluding districts), plus every benchmark city regardless of size: **2,637 cities in 164 countries**.

| Source | License | What it provides |
|---|---|---|
| GeoNames | CC BY | City list, coordinates, population, elevation, capital flag, alternate names, country/admin metadata |
| Wikivoyage (en) | CC BY-SA | See/Do listings (`landmarks`, `reviews`), Understand (`about`), Get in/around (`traffic`), Eat/Drink (`food`), Buy/Work/Learn (`economy`), Stay safe/healthy (`safety`), Respect/Talk (`culture`); district sub-pages for large cities |
| Wikipedia (en) | CC BY-SA | Lead, history, economy, culture/demographics/sport/religion/media, transport, climate/geography, cityscape/tourism (`w_*` groups); mapped via Wikidata sitelinks |
| World Bank | CC BY 4.0 | Country age shares, migration, urbanisation, GDP per capita, tourist arrivals, road deaths, homicide, internet, PM2.5, Gini |
| CIA Factbook | Public domain | Country religion shares, ethnic groups, languages, median age, nationality |
| WorldClim 2.1 | CC BY 4.0 | 10-arc-minute climate normals sampled at city coordinates |
| US Census ACS | Public domain | True city-level age, race/ethnicity, foreign-born, commute, income, home value, education (229 US cities) |
| ConceptNet Numberbatch, word2vec, GloVe | CC BY-SA / Apache / PD | Pretrained word spaces |

Matching is done by coordinates (Wikivoyage `{{geo}}` within 60 km), state or GeoNames ID, never by bare name, because an early build gave Paris the nicknames of Paris, Tennessee. Ambiguous names (English words such as *nice*, *bath*, *mobile*, and names shared with a namesake at least one-third as large) are excluded from name matching and training targets but remain in the meaning tests.

**Text volume.** 15 evidence groups are parsed and 14 are used for scoring (`w_about` is never used); mean total per city is ~29k characters (median ~19k), capped at 40k per group. These counts are at the `geo` mask level. Largest groups: `reviews` (mean 5,880 chars), `traffic` (4,089), `w_history` (3,423), `food` (3,146), `w_culture` (2,995), `about` (1,912). All groups together yield ~5.7 million matched token occurrences. The data I was originally asked to use is `landmarks + reviews + traffic`; the other 11 scored groups were collected as candidates and evaluated by ablation.

**Benchmarks.** Two independent meaning benchmarks, never used for training:

- `associations.txt`: 163 cities, LLM-written before any method ran, 3–10 words per city (mean 5.6).
- `nicknames.json`: 331 cities in the file, of which 310 match a city in the 2,637-city list; human-written from Wikipedia lists and Wikidata, 1–17 words (mean 3.1).
- A fixed city split (`split.json`) assigns 209 dev cities (used to choose settings) and 209 test cities (reported once) uniformly across all word spaces. The association benchmark has 82 dev and 81 test cities, and the nickname benchmark 154 dev and 156 test.

**Word spaces.** Three static 300-d spaces were compared: word2vec (GoogleNews, 254,218 words kept), GloVe (wiki-gigaword, 98,256), and ConceptNet Numberbatch (100,449, restricted to word2vec's vocabulary for comparability). Numberbatch was selected as the output space because it scored best on dev. Name vectors exist for 2,468 cities in word2vec, 2,190 in GloVe and 1,569 in Numberbatch, so name-based methods and name-match scores cover different numbers of cities in each space. `all-mpnet-base-v2` (768-d sentence encoder) was tested as an optional space/feature source and used to encode WordNet glosses, but rejected as the main space.

## 4. Data processing

**Parsing.** Wikivoyage and Wikipedia wikitext are parsed into 15 section-mapped text groups (`src/features.py`); 14 are used for scoring. Templates, references, images, tables and URLs are stripped. See/Do listing names become `landmarks`; listing descriptions and prose become `reviews` (Wikivoyage text stands in for reviews: it is openly licensed, covers 2,637 cities, and is edited and mostly positive, so real reviews will be noisier).

**Masking (leakage control).** Every text group is stored at two levels:

- `own`: the city's own name, foreign/alternate spellings (`Wien`, `Milano`), derived forms (`Parisian`, `Detroiters`) and the Wikipedia title are removed, so the name cannot simply be copied from the text.
- `geo`: additionally every country, capital, demonym, language, region, other city name and continent adjective is removed, forcing methods to use what the place is *like*, not where it *is*. Evaluation uses `geo`.
- `nonick` (applied at load time for final scoring): removes sentences that could state a nickname ("nicknamed the Steel City", slogans, "X of Y" patterns) or contain two of the city's benchmark nickname words. This removes 4.3% of the text and lowered the headline meaning by about 0.01 and the nickname score by about 0.02; before the fix, text could state a benchmark answer outright.

![Cities by continent and text per evidence group](figures/corpus_shape.png)

**Tokenisation and stop words.** Text is split on punctuation; possessives (`'s`) and stray apostrophes are stripped; tokens are lower-cased. Stop words (a fixed list of function words plus travel boilerplate such as *see*, *get around*, *near*), tokens shorter than three characters, and digits are discarded. The remaining tokens are matched **greedily as 3-, 2- and 1-grams** against the embedding vocabulary so multi-word concepts ("opera house", "new york") are kept as one unit. No lemmatizer or stemmer is applied: inflected forms are matched as they appear in the pretrained vocabulary, which already contains inflections and phrases. Words occurring in fewer than three cities are dropped from the evidence vocabulary (47,474 words in word2vec; 40,094 in GloVe; 39,899 in Numberbatch).

**Bag-of-words matrices.** Each word is turned into one of three weights:

- *mean*: raw count;
- *tf-idf*: `log(1+count) × log(n_cities / document_frequency)`;
- *PPMI*: how much **more** this city uses the word than other cities do. With damped column totals `tot = col_sum^0.75` (normalised), `p = (count / city_total) / tot[word]`, weight `= max(log p, 0) × count/(count+1)`. The `count/(count+1)` factor shrinks one-off words.

![How a number becomes words](figures/numbers_as_words.png)

**4.1 Numerical data into words.** Numeric attributes are not passed into the word space raw; they are verbalised through hand-written anchor words so they act as directions in the same space. Each feature has a high-value word list `H` and a low-value word list `L`:

```
anchor = unit(mean_{w in H} v_w) - unit(mean_{w in L} v_w)     # one-sided if L is empty
city_vector = unit( Σ_f z_f · anchor_f )
```

where `z_f` is the feature's z-score across cities, clipped to ±4, with missing values set to the mean (0). If a word in a list is absent from the chosen word space it is skipped.

Feature groups and examples (full 30-feature and 24-ACS tables are in `docs/DATA.md`, Section 5c):

| Feature | High-value anchor words | Low-value anchor words |
|---|---|---|
| `log_pop` | metropolis, crowded, skyscrapers, bustling | town, small, quiet, village |
| `abs_lat` | cold, winter, northern | tropical, equatorial |
| `elevation` | mountain, altitude, highland | coastal, seaside, port |
| `is_capital` | government, parliament, embassies | none (one-sided) |
| `c_age_65up` | elderly, retirees, aging | young, youthful |
| `c_migrant_pct` | immigrants, multicultural, cosmopolitan, expatriates | homogeneous |
| `c_log_gdp_pc` | wealthy, expensive, luxury | poverty, slums, cheap |
| `c_rel_muslim` | mosque, islam, minarets | none (one-sided) |
| `k_temp` | hot, tropical | cold, snow |
| `k_rain` | rain, humid, monsoon | desert, dry, arid |
| ACS `age_25_34` | young, professionals, nightlife | none (one-sided) |
| ACS `tra_transit` | subway, transit, trains | none (one-sided) |
| ACS `eco_degree` | educated, university | industrial, factories |

Notes: `c_urban_pct` has no anchor entry and is therefore ignored by `verbalise`; 19 of 24 ACS features have anchors. Numbers can be used alone (`Numbers as words only`, meaning 0.598 to 0.612 across the three spaces), added to text with a small weight, or passed as raw standardised features to linear/neural models. A key finding is that numbers must be **city-level** and weighted low: at weight 0.3 census data looked useless, while at 0.05–0.1 city-level ACS adds +0.007 on US test cities and beats shuffled-census control.

## 5. Experiments

### 5.1 Evaluation

For a city vector `u_c` and words `w`, the score matrix is `S[c, w] = u_c · v_w`. Column-centring removes hub words shared by all cities. Two complementary statistics per city are computed:

- **city→word (c2w)**: AUC ranking the city's gold words above all other pool words;
- **word→city (w2c)**: mean percentile rank of the city among all cities for each of its gold words.

The per-city **meaning** score is `(c2w + w2c)/2`; chance is 0.5, perfect is 1. The headline number averages the association and nickname benchmarks on the held-out **test** cities. **Name matching** is reported separately as MRR / H@1 / H@10 of retrieving a city's own name vector among all cities.

All analyses use out-of-fold prediction (5 city folds; models never see the scored city's name vector), paired bootstrap 95% confidence intervals over cities, and a country-held-out stress test.

### 5.2 Methods compared

**Reference points.** *City name's own vector* (the existing token vector; baseline to beat), *always the mean city* (floor), *numbers as words only*.

**Untrained averages.** *Plain*, *tf-idf* and *PPMI* averages pool the weighted evidence words, map them to word vectors, centre across cities and normalise.

**WordFit (new, untrained).** Instead of averaging, solve for the vector `p` whose dot products with ordinary word vectors best reproduce each word's distinctiveness:

```
p = argmin_p Σ_w f_w (p · v_w - y_w)^2 + λ |p|^2
```

with `y_w` the word's PPMI distinctiveness and `f_w` its evidence weight. The closed form is the weighted average of word vectors times `(C + λI)^-1`, where `C` is the covariance of the evidence-word vectors. The inverse covariance whitens the space and removes directions shared by all words, which dominate a plain average. `λ` was set per space (1.0 for word2vec, 0.3 for GloVe and Numberbatch). A whitening control applying the same correction to other methods lowered their scores, so the gain is not an artifact of the metric.

**Trained methods (learn from city-name vectors).** *kNN cities* (softmax-weighted average of the 10 nearest training cities' name vectors); *ridge regression* (pooled features → name vector, dual form); *anchored ridge* (same, shrunk toward the PPMI average instead of zero); *MLP + contrastive* (small network trained with symmetric InfoNCE plus cosine loss to match its own name vector against a batch); *CityLens* (output is always a positive combination of word vectors: learned per-word salience network over word vector + idf + case, one learned gate per evidence group, tunable number anchors, optional whitening; trained self-supervised to predict the distinctive words of withheld evidence groups, optionally with a name-matching loss); *dictionary / gloss map* (learn definition → word vector from WordNet glosses, apply to city text; first sweep only, dropped).

**Blends.** `WordFit + CityLens` (equal weight) and `WordFit + name` (0.5 weight on the name vector).

### 5.3 Main results (test cities)

<!-- table:main -->
| Method | Meaning, word2vec | Meaning, GloVe | Meaning, Numberbatch | Associations / nicknames (Numberbatch) | Gain over the name's own vector (Numberbatch, 95% CI) | Name match, MRR (Numberbatch) |
|---|---|---|---|---|---|---|
| WordFit + name | 0.810 | 0.787 | 0.827 | 0.923 / 0.731 | +0.030 [+0.013, +0.047] | n/a |
| WordFit + CityLens | 0.782 | - | 0.816 | 0.912 / 0.720 | +0.019 [-0.001, +0.039] | 0.60 |
| WordFit | 0.798 | 0.780 | 0.810 | 0.905 / 0.715 | +0.013 [-0.007, +0.034] | 0.57 |
| Average, tf-idf | 0.772 | 0.742 | 0.802 | 0.894 / 0.710 | +0.005 [-0.014, +0.025] | 0.47 |
| Average, PPMI | 0.774 | 0.744 | 0.800 | 0.892 / 0.708 | +0.003 [-0.017, +0.024] | 0.48 |
| CityLens (trained) | 0.753 | - | 0.799 | 0.897 / 0.702 | +0.003 [-0.018, +0.023] | 0.57 |
| City name's own vector | 0.779 | 0.736 | 0.797 | 0.901 / 0.693 | - | n/a |
| Anchored ridge | 0.755 | 0.709 | 0.790 | 0.868 / 0.712 | -0.007 [-0.024, +0.010] | 0.40 |
| Average, plain | 0.764 | 0.731 | 0.786 | 0.878 / 0.694 | -0.010 [-0.031, +0.011] | 0.45 |
| WordFit, only the data you listed | 0.755 | 0.749 | 0.767 | 0.862 / 0.672 | -0.029 [-0.051, -0.007] | 0.44 |
| Ridge regression | 0.726 | 0.678 | 0.757 | 0.826 / 0.688 | -0.039 [-0.057, -0.022] | 0.30 |
| MLP + contrastive | 0.721 | - | 0.753 | 0.824 / 0.682 | -0.044 [-0.062, -0.025] | 0.35 |
| kNN cities | 0.691 | 0.636 | 0.704 | 0.777 / 0.632 | -0.092 [-0.113, -0.071] | 0.13 |
| Numbers as words only | 0.604 | 0.598 | 0.612 | 0.649 / 0.575 | -0.185 [-0.218, -0.153] | 0.05 |
| Always the mean city | 0.488 | 0.512 | 0.474 | 0.481 / 0.466 | -0.323 [-0.355, -0.291] | 0.00 |
<!-- /table:main -->

![Gain over the name vector](figures/gain_over_name.png)

![Meaning by method and word space](figures/meaning_by_space.png)

Name match is computed over the clean cities of each space (2,313 in word2vec and 1,426 in Numberbatch), so it is not comparable across spaces. Findings: WordFit alone beats the PPMI average in all three spaces (by 0.024, 0.037 and 0.010) and the plain average by more (0.034, 0.049 and 0.024); WordFit + name wins on meaning everywhere; trained models never win on meaning because they learn to imitate name vectors, which are often wrong (*kyoto* → treaty); WordFit + CityLens is best at telling cities apart by name; country-held-out results are unchanged for WordFit (0.798).

### 5.4 Data ablations

Change in meaning when one source is added to `landmarks + reviews + traffic` (WordFit, word2vec, all benchmark cities, paired bootstrap):

| Added source | Change (95% CI) |
|---|---|
| Encyclopedia introduction | +0.019 [+0.014, +0.024] |
| Guidebook "what is this city" section | +0.016 [+0.011, +0.022] |
| Encyclopedia economy | +0.009 [+0.005, +0.014] |
| Encyclopedia culture, sport, media | +0.008 [+0.004, +0.013] |
| Encyclopedia history | +0.007 [+0.003, +0.012] |
| City-level US census numbers (US test cities, word2vec, weight tuned on dev) | +0.007 [+0.004, +0.010] |
| Size, altitude, latitude, capital status | +0.002 [+0.001, +0.003] |
| Guidebook food and economy; encyclopedia climate and transport; country-level age, culture and road deaths | no clear effect |
| Guidebook etiquette; guidebook safety | at most slightly negative (-0.003 and -0.004; the intervals end at or just below zero) |
| All text sources together | +0.033 [+0.024, +0.043] |

![What each extra source adds](figures/ablation_add.png)

Of the listed sources alone, reviews score highest (0.736), then landmarks (0.719), then traffic (0.680); they are not enough by themselves (0.767 vs 0.797 for the name vector in Numberbatch). Text volume shows diminishing returns: ~1,000 words/city captures most of the benefit (0.745 vs 0.752 at 3,000), while at 300 words or fewer plain averaging is as good or better.

### 5.5 Other checks and rejected ideas

![Text volume](figures/text_volume.png)

![Census weight](figures/census_weight.png)

- **Nickname leakage fix**: after removing sentences that could state a nickname, scores dropped ~0.01–0.02; WordFit + name's lead and WordFit's lead over averaging survived. Tuned per-group weights, which helped only while nicknames were in the text, were dropped.
- **Rejected** (dev): re-weighting words by theme agreement (WordFit `sharpen`), down-weighting proper nouns globally, reliability shrinkage, tuned per-group weights, dropping names colliding with English words, dictionary map, mpnet as the main word space (weak city separation), raw numbers at large weight.

### 5.6 The first idea, measured: embed the cleaned description

The introduction describes my first idea: take a cleaned description and embed it directly. I never kept a clean result for it, so I ran it properly on the test cities (`src/enc_baseline.py`, `results/enc_baseline.json`). I cut each city's nickname-masked text into chunks of about 170 words (at most 6 per evidence group), embedded them with `all-mpnet-base-v2`, averaged per group, centred across cities and summed the groups. Nothing is fitted. The vector is scored in mpnet's own space against mpnet's embedding of each benchmark word.

| Row (mpnet space) | Meaning | Gain over mpnet's name vector (95% CI) |
|---|---|---|
| City name only | 0.706 | n/a |
| Cleaned descriptions | 0.764 | +0.058 [+0.034, +0.082] |
| Cleaned descriptions, only the data you listed | 0.733 | +0.027 [+0.003, +0.051] |
| Descriptions + 0.3 x name | 0.771 | +0.065 [+0.045, +0.085] |
| Descriptions + 0.5 x name | 0.770 | +0.064 [+0.046, +0.082] |
| Descriptions + 1.0 x name | 0.763 | +0.057 [+0.043, +0.071] |

![Sentence encoder against WordFit](figures/encoder_baseline.png)

What I take from it:

- Embedding the cleaned text clearly beats mpnet's own name vector, so the text carries real meaning even with no fitting. Of the sources I was given, the listed data alone is weaker (0.733).
- It does not beat WordFit. WordFit scores 0.810 in Numberbatch and 0.798 in word2vec, against 0.764 for the encoder and 0.770 with the name added. The spaces and their scoring vocabularies differ, so I read this as indicative, not exact.
- A sentence encoder is built for sentences, and the benchmark words are single tokens, which is an awkward input for it. That may understate what the encoder can do.
- I printed three name weights (0.3, 0.5 and 1.0) on the test cities and did not choose among them. The differences between them are within noise.
- This bears on the "naive approach" in Section 1. The plain average of word vectors scores 0.786 in Numberbatch (-0.010 [-0.031, +0.011] against the name vector), so it is close to the name vector but not above it. It is not as bad as the introduction may suggest. The correction WordFit makes is what lifts it to 0.810.

## 6. Conclusions

1. **I recommend WordFit as the best untrained method and default.** Solving for the whitened vector whose dot products reproduce PPMI distinctiveness consistently beats averaging, is simple, requires no training, and cannot collapse to a name-vector lookup.
2. **I recommend WordFit + name** when the name vector is trustworthy; it gives the highest meaning (0.827 in Numberbatch test cities). For hijacked or ambiguous names, use WordFit alone (`--evidence`), which still scores 0.810 and avoids *kyoto → treaty* leakage.
3. **Trained models are not worth it for meaning**: ridge, anchored ridge, kNN, contrastive MLP and CityLens all learn "which region is this" and imitate noisy name vectors. CityLens is useful only as a name-matching blend.
4. **Data matters more than architecture.** The originally listed sources are insufficient; encyclopedic/guidebook overview text, economy, culture, history and city-level census numbers add measurable signal. City-level numbers must be weighted low; country-level numbers are weak proxies. About 1,000 words per city is enough to capture most of the benefit.
5. **Evaluation must be leak-free.** City names, derived forms, locations and nickname sentences had to be masked; benchmarks had to be independent of training. The remaining limits are listed in Section 8.

## 7. Reproducibility

- **Hardware and software.** Python 3.12.12, numpy 2.4.6, scipy 1.17.1, torch 2.13.0, matplotlib 3.10.9, on a laptop with an NVIDIA RTX 4050 (6 GB). The GPU is used for the sentence encoder and for training the neural methods. WordFit itself runs on the CPU.
- **When the data was fetched.** Every raw file in `data/raw` was downloaded on 15 December 2026. Wikipedia, Wikivoyage and Wikidata change over time, so a rebuild will pull slightly different text and the numbers will move a little.
- **Seeds.** One global seed, `SEED = 0` in `src/lib.py`, fixes the 5 city folds. Bootstrap intervals use seed 0 (3,000 or 4,000 resamples depending on the script). Neural methods train with one seed (0) each, so I have no estimate of their run-to-run variance.
- **Time.** Collection takes 2 to 3 hours because public APIs throttle; every collector resumes where it stopped. Scoring all methods is much faster.
- **Not in the repository.** `data/raw/` and `data/processed/` are git-ignored (about 3.2 GB each). That includes the word spaces, the cached feature objects, `model.npz` and `city_vectors.npz`. The deployed vectors have to be rebuilt with `./run.sh` or, once the data exists, with `python src/cityvec.py build`. What is in the repository is the code, the frozen benchmarks and split (`data/gold/`), and every result file (`results/`).
- **Figures and tables.** `python src/figures.py` redraws every figure from `results/*.json` (the corpus figure also needs `data/processed/cities.json`). `python src/make_tables.py` rewrites the main results table from `results/final.json`, so the table cannot drift from the result file.
- **Tooling.** I used Antigravity and Gemini web interface to write the code, run the experiments and draft these documents. The association benchmark was written by an LLM. All the code and all the information was later reviewed, and fixes were made accordingly. Everything reported in this paper was also verified by me. `docs/DECISIONS.md` records why each choice was made.

## 8. Known weaknesses

I would rather state these than have an evaluator find them.

1. **The metric is mine.** "Meaning" is a score I designed, and I never checked it against human judgement of what a city means. It rewards agreement with two word lists.
2. **The benchmarks are small and uneven.** The scored test set has 81 association cities and 156 nickname cities. Differences below about 0.02 are within noise; WordFit alone against the name vector (+0.013 in Numberbatch) is an example, because its interval includes zero. One benchmark was written by an LLM, and the nickname benchmark is mostly US, Indian, British and Canadian cities.
3. **"Reviews" are guidebook prose.** Wikivoyage text is edited and mostly positive. I have not tested real user reviews, social posts or photos.
4. **The test set was scored twice.** The first scoring let text state a benchmark nickname outright. I removed those sentences (4.3% of the text), re-scored, and reported the new numbers. The original numbers are kept in `results/*_v1_before_leak_fix.json`.
5. **Not everything was blind.** Name-match scores were visible while I developed the methods. Test-set rows for the encoder baseline were printed for several name weights. Every setting in the main table was chosen on dev cities.
6. **Hijacked names leak back in.** `+ name` brings back what is wrong with the name vector (Kyoto regains *treaty*). In Numberbatch, the deployed space, only 1,569 of 2,637 cities have a name vector at all, and 1,426 are clean enough for name-match scoring.
7. **Cross-space comparisons are indicative.** Scores in different spaces use different vocabularies, so only the ordering within a space is exact.
8. **Some rejected ideas have thin evidence.** The dictionary map (0.734 on dev) has no saved log because it came from my first sweep. The mpnet-as-word-space result (0.772 on dev) is in `results/logs/spaces.log`.
9. **The pipeline script has not been run from an empty folder.** `run.sh` records the steps as I ran them. The pieces were each run, and the results here come from those runs.

## 9. Where to find things (evaluator map)

| What the task asked | Where it is answered |
|---|---|
| Embeddings in the same space as ordinary words | Section 2, `src/cityvec.py`; Numberbatch is the output space |
| Use landmarks, age, culture, traffic and reviews | Sections 3 and 4; `results/ablations.json` (what each source adds) |
| Build contender methods and test them | Sections 5.2 and 5.3; `src/final.py` writes `results/final.json` |
| Identify more data points that help | Section 5.4 and the README; `src/ablate.py` writes `results/ablations.json` |
| Generate data if needed | I used real data on purpose (Section 3); the only text I did not collect is the association benchmark |
| New architectures | WordFit (`wordfit` in `src/methods.py`) and CityLens (`src/neural.py`) |
| Why each decision was taken | `docs/DECISIONS.md` |
| Every number in the paper | `docs/EVALUATION_GUIDE.md` maps each table to its result file and script |

## Appendix A. Numerical anchor mapping

The complete mapping is in `docs/DATA.md` Section 5c. It is also reproduced in the LaTeX/PDF version of this paper (Table 4 and Table 5).
