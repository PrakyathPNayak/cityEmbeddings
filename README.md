# City semantics

Gives a city a vector in the same space as ordinary words, built from evidence about the city, so that it reflects what
the place means to people. `casino gambling` finds Las Vegas, Macau and Reno; Detroit's neighbours include *ford,
automotive, bankruptcy, revitalization, funk*.

## Result

Use **WordFit + name**: WordFit (new here, needs no training) on text about the city, plus the city name's existing word
vector. It has the highest meaning score in all three word spaces. For a city with no word vector, use WordFit alone.

Scores are on test cities. *Meaning* says how well the vector ranks the right words for a city and the right cities for a
word: 0.5 is chance, 1 is perfect. It is the average of two benchmarks, LLM-written associations and human-written nicknames.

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

- WordFit alone beats plain averaging in all three spaces (by 0.024, 0.037 and 0.010), narrowly in Numberbatch.
- WordFit alone is clearly better than the name's own vector only in GloVe. In word2vec and Numberbatch the intervals include zero.
- Trained models never win on meaning. They learn to imitate name vectors, which are often wrong about meaning: `kyoto` sits next to *protocol, emissions, treaty*.
- WordFit + CityLens is best for telling cities apart by name.
- Name match covers all usable cities, not only test ones, and was visible during development.

## How WordFit works

1. For each type of evidence, score every word by how much more this city uses it than other cities do (PPMI).
2. Find the vector `p` whose dot products with ordinary word vectors best reproduce those scores:
   `p = argmin sum_w (p.v_w - y_w)^2 + lambda |p|^2`. In closed form this is the weighted average of the word vectors
   times the inverse of their covariance. Plain averaging skips that inverse, so directions shared by all words dominate.
3. Add up the evidence types.

## Which data helps

**The data you listed is not enough by itself.** Landmarks, reviews and traffic text with country-level age, culture and
traffic numbers score 0.767 in Numberbatch, below the name's own vector (0.797). Combined with that vector they add
+0.005 [-0.012, +0.022], which is no clear gain (GloVe: +0.035 [+0.018, +0.053]).

What to add. Change in meaning when one source joins landmarks + reviews + traffic text (0.752; all benchmark cities, word2vec):

| Source | Change (95% CI) |
|---|---|
| Encyclopedia introduction | +0.019 [+0.014, +0.024] |
| Guidebook "what is this city" section | +0.016 [+0.011, +0.022] |
| Economy and industry | +0.009 [+0.005, +0.014] |
| Culture, sport, media | +0.008 [+0.004, +0.013] |
| History | +0.007 [+0.003, +0.012] |
| City-level age, culture and commute numbers (US Census; US test cities) | +0.007 [+0.004, +0.010] |
| Size, altitude, latitude, capital status | +0.002 [+0.001, +0.003] |
| Food, climate, country-level age, country-level culture, country-level road deaths | no clear effect |
| All text sources | +0.033 [+0.024, +0.043] |

- Age, culture and traffic numbers must be **city-level**, and need a small weight (0.05 to 0.1). At 0.3 they hurt.
- Of your sources, reviews are strongest alone (0.736), then landmarks (0.719), then traffic text (0.680).
- About 1,000 words per city gets most of the benefit (0.745, against 0.752 at 3,000). At 300 words or fewer, plain averaging is as good or better.

Worth trying next, not tested here:

- Real user reviews: what people say, rather than what a guidebook editor says.
- Social posts and forum threads about the city: closest to "what it means to people".
- Nicknames and slogans: they state the meaning directly. Kept out here because they are a benchmark.
- Photos through CLIP, which places images and text in one space.
- OpenStreetMap counts of bars, temples, beaches, factories: city-level numbers with worldwide coverage.
- Festivals, sports teams, films and songs set in the city.

## Use

```bash
./run.sh                                             # full pipeline, about 3 GB and several hours
.venv/bin/python src/cityvec.py words Detroit        # nearest everyday words
.venv/bin/python src/cityvec.py cities casino gambling
.venv/bin/python src/cityvec.py words Kyoto --evidence   # ignore the name's own vector
```

```python
from cityvec import CityVec
m = CityVec()
v = m.embed({"landmarks": "...", "reviews": "...", "traffic": "...", "about": "..."}, name="Kyoto")
v @ m.vec("temple")
```

`embed` takes text only. Numbers are handled in `methods.verbalise` and `census.py`.

## Limits

- One benchmark was written by an LLM. The other is mostly US, Indian, British and Canadian cities.
- "Reviews" here are guidebook descriptions. Re-run `src/ablate.py` on yours.
- The test cities were scored twice. The first time, text could state a benchmark nickname outright. Those sentences are now removed (4.3% of text), which lowered the scores by about .01. Original numbers: `results/final_v1_before_leak_fix.json`.
- A hijacked name leaks back in through "+ name": Kyoto regains *treaty*. `--evidence` avoids that.
- `run.sh` collects the steps as they were run; it has not been run end to end from an empty folder.

Data: Wikivoyage and Wikipedia (CC BY-SA), GeoNames (CC BY), World Bank, CIA Factbook, WorldClim, US Census, ConceptNet Numberbatch (CC BY-SA).
Reasons behind each choice, and what failed: [docs/DECISIONS.md](docs/DECISIONS.md).
