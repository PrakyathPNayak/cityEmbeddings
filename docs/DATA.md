# Data inventory

Everything this project knows about the world, where it came from, and what is derived from it.
All counts below are measured from the checked-in `data/` directory.

## 1. At a glance

| Item | Size / coverage |
|---|---|
| Cities | 2,637 (164 countries, 6 continents) |
| Raw text | 76.4 MB at the `geo` mask level (79.9 MB at `own`, 73.1 MB after nickname sentences are removed), 15 parsed evidence groups, 14 of them used for scoring (`w_about` is parsed but never used) |
| Matched token occurrences | ~5.7 million (word2vec vocabulary) |
| Numeric features | 30 city/country features + 24 US-census features for 229 cities |
| Word spaces | 3 × 300-d (word2vec, GloVe, Numberbatch) + optional 768-d mpnet |
| Meaning benchmarks | 163 cities (LLM associations) and 310 cities (human nicknames; the file holds 331, and 310 of them are in the city list). Fixed split of the 418 benchmark cities: 209 dev / 209 test. Test cities scored: 81 association and 156 nickname |
| Deployed model | `WordFit + name`, one 300-d vector per city in Numberbatch space |
| On-disk footprint | ~3.2 GB `data/raw` + ~3.2 GB `data/processed` (decimal GB; both are 3.0 GiB as `du` reports them). Neither is in the repository |

Pipeline: `collect.py` → `data/raw` → `build_spaces.py` / `features.py` → `data/processed` → sweeps / `final.py` / `ablate.py` → `results/` → `cityvec.py` → deployed vectors.

## 2. City universe

Universe: every GeoNames place with population ≥ 100,000 (excluding city districts, `PPLX`), plus every benchmark city regardless of size. Chosen by `geonames()` in `src/collect.py:31-44`.

| Property | Value |
|---|---|
| Cities | 2,637 |
| Countries | 164 |
| Continents | Asia 1,140 · Europe 579 · North America 424 · Africa 250 · South America 215 · Oceania 29 |
| Population | min 32,965 · median 282,448 · max 24,874,500 |
| Cities with a name vector | 2,468 in word2vec, 2,190 in GloVe, 1,569 in Numberbatch |
| "Clean" cities (usable for training / name retrieval) | 2,313 in word2vec, 2,046 in GloVe, 1,426 in Numberbatch |
| US cities with ACS census data | 229 |

Per-city metadata in `data/processed/cities.json`:

| Field | Source | Meaning |
|---|---|---|
| `country`, `continent` | GeoNames / iso | Country name and continent code |
| `lat`, `lon` | GeoNames | Coordinates, used to validate page matching and sample climate rasters |
| `pop` | GeoNames | Population |
| `runner_up` | GeoNames | Population of largest same-named place; used to flag ambiguous names (namesake ≥ ⅓ size) |
| `gold` | benchmarks | Whether the city is in the association benchmark (163 cities). Nickname cities are not flagged here; they come from `data/gold/nicknames.json` |
| `own`, `geo` | Wikivoyage / Wikipedia | Text per evidence group under the two masking levels |
| `num` | World Bank, CIA, WorldClim, GeoNames | 30 numeric features (standardised at load) |
| `acs` | US Census ACS | 24 city-level features for US cities with population > 50k (229 cities) |

## 3. Raw data sources

| Source | License | What it provides | Raw file(s) | Size |
|---|---|---|---|---|
| GeoNames | CC BY | City list, coordinates, population, elevation, capital flag, alternate names, country info, admin-1 names | `data/raw/geonames/` | ~20 MB |
| Wikivoyage (en) | CC BY-SA | City travel pages: See/Do listings, Understand, Get in/around, Eat/Drink, Buy/Work, Stay safe, Respect/Talk; district sub-pages for huge cities | `data/raw/voyage.json`, `voyage_alt.json` | 141 MB |
| Wikipedia (en) | CC BY-SA | City article sections: lead, history, economy, culture/demographics/sport/religion/media, transport, climate/geography, cityscape/tourism | `data/raw/wiki.json`, `wiki_pages.json` | 339 MB |
| Wikidata | CC0 | Sitelinks used to map a Wikivoyage page to the right Wikipedia article (avoids "New York" the state) | fetched live via API in `collect.py:120-136` | – |
| World Bank | CC BY 4.0 | Country-level age shares, migration, urbanisation, GDP per capita, tourist arrivals, road deaths, homicide, internet, PM2.5, Gini | merged into `country.json` | – |
| CIA World Factbook | Public domain | Country religion shares, ethnic groups, languages, median age, nationality | merged into `country.json` | – |
| WorldClim 2.1 | CC BY 4.0 | 10-arc-minute climate normals (1970–2000) sampled at city coordinates: temperature, precipitation, seasonality, solar radiation, wind, vapour | `data/raw/worldclim/*.tif` | ~300 MB |
| US Census ACS (Census Reporter API) | Public domain | Real city-level age, race/ethnicity, foreign-born, commute, income, home value, education | `data/raw/acs.json` | 3 MB |
| ConceptNet Numberbatch 19.08 | CC BY-SA 4.0 | Word vectors (output space) | `data/raw/numberbatch.gz` | 325 MB |
| word2vec GoogleNews 300 | Apache 2.0 (gensim-data) | Word vectors (comparison space) | `data/raw/w2v.gz` | 1.7 GB |
| GloVe wiki-gigaword 300 | Public domain (gensim-data) | Word vectors (comparison space) | `data/raw/glove.gz` | 394 MB |
| `all-mpnet-base-v2` | Apache 2.0 | Optional sentence encoder for document features and glosses | downloaded via sentence-transformers | – |
| Gold benchmarks (in-repo) | – | LLM associations + human nicknames + fixed split | `data/gold/` | 40 KB |

## 4. Text evidence

Wikivoyage and Wikipedia text is parsed into 15 groups (`src/features.py:14-65`). Scoring uses 14 of them; `w_about` (Wikipedia cityscape and tourism, 357 cities) is parsed but never used. The character counts below are at the `geo` mask level, the one evaluation uses. Max 40,000 characters per group per city; a city needs ≥600 characters of See+Do text to be usable.

| Group | Origin | Sections | Cities with text | Mean chars | Median (non-empty) | Max |
|---|---|---|---|---|---|---|
| `reviews` | Wikivoyage | See/Do listing descriptions + prose | 2,637 | 5,880 | 3,153 | 39,484 |
| `traffic` | Wikivoyage | Get in, Get around | 2,616 | 4,089 | 2,152 | 39,298 |
| `food` | Wikivoyage | Eat, Drink | 2,470 | 3,146 | 1,431 | 39,484 |
| `economy` | Wikivoyage | Buy, Work, Learn | 2,236 | 1,098 | 676 | 22,172 |
| `safety` | Wikivoyage | Stay safe, Stay healthy | 1,077 | 575 | 730 | 21,840 |
| `culture` | Wikivoyage | Respect, Talk | 296 | 86 | 458 | 12,946 |
| `landmarks` | Wikivoyage | See/Do listing names and links | 2,607 | 576 | 303 | 21,245 |
| `about` | Wikivoyage | Understand | 2,637 | 1,912 | 1,148 | 29,022 |
| `w_lead` | Wikipedia | Article lead | 2,400 | 936 | 814 | 7,529 |
| `w_history` | Wikipedia | History | 1,959 | 3,423 | 4,697 | 8,048 |
| `w_culture` | Wikipedia | Culture, demographics, arts, sport, religion, media | 1,785 | 2,995 | 2,332 | 24,654 |
| `w_economy` | Wikipedia | Economy | 1,510 | 1,274 | 1,658 | 7,827 |
| `w_traffic` | Wikipedia | Transport | 1,482 | 1,141 | 1,432 | 7,791 |
| `w_climate` | Wikipedia | Climate, geography | 1,808 | 1,465 | 1,381 | 12,899 |
| `w_about` | Wikipedia | Cityscape, tourism | 357 | 357 | 1,834 | 10,314 |

The subset I was asked to use ("what you listed") is `landmarks + reviews + traffic`. The other 11 scored groups are candidate extra sources evaluated in `ablate.py`.

### Masking levels

Every text group is stored in two versions (`features.py:1-6`):

| Mask | What is removed | Used for |
|---|---|---|
| `own` | City's own name, alternate/foreign spellings (`Wien`, `Milano`), derived forms (`Parisian`, `Detroiters`), Wikipedia article title | Production / deployment (keeps all evidence) |
| `geo` | `own` plus every country, capital, demonym, language, region, other city name and continent/region adjective | Evaluation (forces meaning, not location) |
| `nonick` (at load) | Sentences matching nickname/slogan/moniker patterns or containing ≥2 of the city's benchmark nickname words (removes 4.3% of text) | Benchmark scoring (prevents leak from text into nickname ground truth) |

Tokenizer: greedy 3/2/1-gram lookup against the word-space vocabulary (so "opera house" is one token); stopwords, tokens ≤2 chars, and digits dropped (`lib.py:83-95`). Words appearing in fewer than 3 cities are excluded from the evidence vocabulary (47,474 words in word2vec; 40,094 in GloVe; 39,899 in Numberbatch). All groups together yield ≈5.7 million matched token occurrences.

## 5. Numeric data

### 5a. 30 per-city features (`cities.json` → `num`)

| Feature | Level | Source | Coverage (of 2,637) |
|---|---|---|---|
| `log_pop` | City | GeoNames | 2,637 |
| `abs_lat` | City | GeoNames | 2,637 |
| `elevation` | City | GeoNames | 2,628 |
| `is_capital` | City | GeoNames feature code `PPLC` | 2,637 |
| `k_temp`, `k_temp_max`, `k_temp_min`, `k_rain`, `k_rain_season`, `k_sun`, `k_wind`, `k_vapour` | City | WorldClim 2.1 | 2,631 each |
| `c_age_0_14`, `c_age_65up` | Country | World Bank | 2,621 each |
| `c_migrant_pct` | Country | World Bank | 2,618 |
| `c_urban_pct` | Country | World Bank | 2,621 |
| `c_road_deaths` | Country | World Bank | 2,609 |
| `c_internet_pct` | Country | World Bank | 2,621 |
| `c_pm25` | Country | World Bank | 2,612 |
| `c_gini` | Country | World Bank | 2,570 |
| `c_log_gdp_pc` | Country | World Bank | 2,611 |
| `c_log_tourist_arrivals` | Country | World Bank | 2,606 |
| `c_log_homicide` | Country | World Bank | 2,591 |
| `c_rel_christian`, `c_rel_muslim`, `c_rel_hindu`, `c_rel_buddhist`, `c_rel_jewish`, `c_rel_unaffiliated` | Country | CIA Factbook | 2,628 each |
| `c_ethnic_diversity` | Country | CIA Factbook (Herfindahl) | 2,005 |

Standardisation at load: z-score by column mean/std, missing → 0 (mean), clip to ±4 (`lib.py:73-75`). For `verbalise`, each feature has hand-written high/low anchor words in `methods.py:43-55`.

### 5b. 24 US city-level census features (`acs`, 229 cities)

| Group | Features | Source table |
|---|---|---|
| Age | `age_under18`, `age_18_24`, `age_25_34`, `age_35_64`, `age_65up`, `age_median` | ACS B01001, B01002 |
| Culture / ethnicity | `cul_white`, `cul_black`, `cul_native`, `cul_asian`, `cul_pacific`, `cul_multi`, `cul_hispanic`, `cul_diversity`, `cul_foreign_born` | ACS B03002, B05002 |
| Traffic / commute | `tra_car`, `tra_transit`, `tra_bike`, `tra_walk`, `tra_wfh`, `tra_minutes` | ACS B08301, B08303 |
| Economy | `eco_income`, `eco_home`, `eco_degree` | ACS B19013, B25077, B15003 |

Only available for US cities > 50k population. Evaluated on US test cities only (`ablate.py:37-53`), and compared against shuffled-census control.

### 5c. Numbers → words anchor mapping

This is how numeric attributes enter the word space without any learned mapper (`verbalise`, `methods.py:42-78`). For each feature with a high-value word list `H` and low-value word list `L`:

```
anchor_vector = unit(mean_{w in H} v_w) - unit(mean_{w in L} v_w)     (a one-sided feature has L = ∅)
city_vector   = unit( Σ_feature standardized_value_feature * anchor_vector_feature )
```

The standardized value is the z-scored, ±4-clipped feature from `lib.py:73-75`. A blank low column means the feature is one-sided (higher value only adds meaning words). Some words in a list may be absent from a given word space and are simply skipped (`methods.py:65`).

**Table A — 30 city/country features (`ANCHORS`, `methods.py:43-55`)**

| Feature | High-value anchor words | Low-value anchor words |
|---|---|---|
| `log_pop` | metropolis, crowded, skyscrapers, bustling | town, small, quiet, village |
| `abs_lat` | cold, winter, northern | tropical, equatorial |
| `elevation` | mountain, altitude, highland | coastal, seaside, port |
| `is_capital` | government, parliament, embassies | — (one-sided) |
| `c_urban_pct` | — | — (**no anchors defined; ignored by `verbalise`**) |
| `c_age_65up` | elderly, retirees, aging | young, youthful |
| `c_age_0_14` | young, children, youthful | elderly, aging |
| `c_migrant_pct` | immigrants, multicultural, cosmopolitan, expatriates | homogeneous |
| `c_road_deaths` | traffic, chaotic, dangerous | orderly, safe |
| `c_internet_pct` | modern, technology | rural |
| `c_pm25` | pollution, smog | clean |
| `c_gini` | inequality, slums | egalitarian |
| `c_log_gdp_pc` | wealthy, expensive, luxury | poverty, slums, cheap |
| `c_log_tourist_arrivals` | tourists, tourism | remote |
| `c_log_homicide` | crime, violence, dangerous | safe, peaceful |
| `c_rel_muslim` | mosque, islam, minarets | — (one-sided) |
| `c_rel_hindu` | hindu, temple | — (one-sided) |
| `c_rel_buddhist` | buddhist, temple, monks | — (one-sided) |
| `c_rel_christian` | church, cathedral | — (one-sided) |
| `c_rel_jewish` | jewish, synagogue | — (one-sided) |
| `c_rel_unaffiliated` | secular | religious, pilgrims |
| `c_ethnic_diversity` | diverse, multicultural | homogeneous |
| `k_temp` | hot, tropical | cold, snow |
| `k_temp_max` | heat, desert | cool |
| `k_temp_min` | warm, tropical | winter, snow, ice |
| `k_rain` | rain, humid, monsoon | desert, dry, arid |
| `k_rain_season` | monsoon | — (one-sided) |
| `k_sun` | sunny, sunshine | cloudy, rain |
| `k_wind` | wind, windy | — (one-sided) |
| `k_vapour` | humid, tropical | dry |

**Table B — 19 US census features (`ACS_ANCHORS`, `src/census.py:1-7`)**

| Feature | High-value anchor words | Low-value anchor words |
|---|---|---|
| `age_under18` | children, families | — (one-sided) |
| `age_18_24` | college, students, university | — (one-sided) |
| `age_25_34` | young, professionals, nightlife | — (one-sided) |
| `age_65up` | retirees, elderly, retirement | — (one-sided) |
| `age_35_64` | — | — (no anchors defined; ignored) |
| `age_median` | retirees, elderly | youthful, students |
| `cul_white` | — | — (no anchors defined; ignored) |
| `cul_black` | african, american, soul | — (one-sided) |
| `cul_hispanic` | hispanic, latino | — (one-sided) |
| `cul_asian` | asian, immigrants | — (one-sided) |
| `cul_native`, `cul_pacific`, `cul_multi` | — | — (no anchors defined; ignored) |
| `cul_diversity` | diverse, multicultural | homogeneous |
| `cul_foreign_born` | immigrants, multicultural | — (one-sided) |
| `tra_car` | driving, suburban, freeways | walkable |
| `tra_transit` | subway, transit, trains | — (one-sided) |
| `tra_bike` | bicycles, cycling | — (one-sided) |
| `tra_walk` | pedestrian, walkable | — (one-sided) |
| `tra_wfh` | software, telecommuting | — (one-sided) |
| `tra_minutes` | traffic, congestion, commuters | — (one-sided) |
| `eco_income` | wealthy, affluent | poverty |
| `eco_home` | expensive, luxury | cheap, affordable |
| `eco_degree` | educated, university | industrial, factories |

Only the 19 ACS features in Table B are actually used by the census ablation (`X[:, j] @ M` over `A = ACS_ANCHORS.keys()`, `ablate.py:38-49`); the remaining 5 ACS features from Table 5b (`age_35_64`, `cul_white`, `cul_native`, `cul_pacific`, `cul_multi`) have no word mapping and are never turned into words. In `ANCHORS`, `c_urban_pct` has no entry, so `verbalise` leaves its anchor direction at zero.

## 6. Word spaces

Each word is a unit vector; dot product = cosine similarity.

| Space | Source model | Dim | Vocabulary kept | Processed file | Size | Role |
|---|---|---|---|---|---|---|
| word2vec | GoogleNews 300 | 300 | 254,218 | `w2v.npz` | 384 MB | Comparison space; default for ablations |
| GloVe | wiki-gigaword 300 | 300 | 98,256 | `glove.npz` | 128 MB | Comparison space |
| Numberbatch | ConceptNet 19.08 | 300 | 100,449 | `numberbatch.npz` | 137 MB | **Output space** (best dev meaning) |
| mpnet | `all-mpnet-base-v2` | 768 | 61,797 | `mpnet.npz` | 198 MB | Alternative space / encoder; rejected as main space |

`build_spaces.py` keeps the top frequent common words plus every city name and benchmark word; Numberbatch is intersected with word2vec's vocabulary so spaces are comparable. word2vec keeps Title_Case city forms (`Nice` the city, not `nice`).

Derived encoder features (`data/processed/enc_geo.npz`, 216 MB):

| Key | Shape | Meaning |
|---|---|---|
| `g_<group>` × 14 | 2,637 × 768 | Mean-pooled mpnet embedding of up to 6 chunks (~170 words) of each city/group text |
| `names` | 2,637 × 768 | mpnet embedding of each city name |
| `pool`, `pool_vec` | 1,113 / 1,113 × 768 | Benchmark word list and its mpnet embeddings |
| `gloss_vec`, `gloss_wid` | 29,710 × 768 | WordNet definition embeddings paired with the defined word's word-space id (excluding `noun.location` and city names) |

## 7. Benchmarks (`data/gold/`)

| Benchmark | Cities in dataset | Words per city (mean / min / max) | Origin | Role |
|---|---|---|---|---|
| `associations.txt` | 163 | 5.6 / 3 / 10 | LLM-written before any method ran | Meaning ground truth #1 |
| `nicknames.json` | 310 (331 entries in the file; 21 are not in the city list) | 3.1 / 1 / 17 | Human-written: Wikipedia lists + Wikidata | Meaning ground truth #2 |
| `split.json` | 418 | – | Fixed city split shared by all spaces | 209 dev (choices) / 209 test (reported). Association: 82 dev / 81 test. Nickname: 154 dev / 156 test |

Never used for training. Gold words are mapped to word-space IDs; words absent from a space are dropped; the city's own name ID is removed. Example: `Paris|romance fashion museum cafe elegance art cuisine chic love perfume`; `Aberdeen → oil, granite, energy`.

## 8. Processed artifacts

| File | What it is | Size |
|---|---|---|
| `data/processed/cities.json` | 2,637 records: metadata, `own`/`geo` text, `num`, `acs` | 162 MB |
| `data/processed/data_<space>_nonick.pkl` | Loaded `Data` object: sparse bag-of-words per group, vocab, targets, folds, gold (word2vec 767 MB, GloVe 474 MB, Numberbatch 486 MB) | ~1.7 GB |
| `data/processed/{w2v,glove,numberbatch,mpnet}.npz` | Word tables (`words`, `vecs`) | ~850 MB |
| `data/processed/enc_geo.npz` | mpnet document, name, pool and gloss embeddings | 216 MB |
| `data/processed/enc_nonick.npz` | mpnet document embeddings of the nickname-masked text (14 groups), used by `src/enc_baseline.py` | 113 MB |
| `data/processed/model.npz` | Deployed WordFit state: Numberbatch words/vectors, kept vocab, whitener `A`, per-group totals and means, `name_mean`, `pmean` | 143 MB |
| `data/processed/city_vectors.npz` | Final city vectors: `cities` (2,637), `vectors` (2,637×300, with name blend), `evidence_only` (2,637×300, WordFit alone) | 7 MB |
| `data/gold/*` | Benchmarks + split | 40 KB |

## 9. What we get out of it

### 9a. Outputs

| Output | How to get it | Example |
|---|---|---|
| City vector (text only) | `CityVec().embed({"landmarks": "...", "reviews": "...", "traffic": "...", "about": "...", "name": ...})` | unit vector in Numberbatch space |
| All 2,637 city vectors | `data/processed/city_vectors.npz`; CLI `src/cityvec.py` | `casino gambling` → Las Vegas, Macau, Reno |
| Words for a city | `src/cityvec.py words Detroit` (optionally `--evidence` to ignore name vector) | *ford, automotive, bankruptcy, revitalization, funk* |
| Cities for a word | `src/cityvec.py cities casino gambling` | nearest 12 cities by dot product |
| Word similarity | `v @ m.vec("temple")` | any word in `model.npz` vocabulary |
| Evaluation | `final.py`, `ablate.py`, `check_*.py`, `enc_baseline.py` on dev/test cities | meaning, associations, nicknames, MRR, H@1, H@10, paired bootstrap CIs |

### 9b. What each data source is worth

Measured with WordFit on all benchmark cities, word2vec, as change when a source is added to `landmarks + reviews + traffic` (`results/ablations.json`, key `add`; figure: `docs/figures/ablation_add.png`):

| Added source | Change in meaning (95% CI) |
|---|---|
| Encyclopedia introduction (`w_lead`) | +0.019 [+0.014, +0.024] |
| Guidebook "what is this city" (`about`) | +0.016 [+0.011, +0.022] |
| Encyclopedia economy (`w_economy`) | +0.009 [+0.005, +0.014] |
| Encyclopedia culture, sport, media (`w_culture`) | +0.008 [+0.004, +0.013] |
| Encyclopedia history (`w_history`) | +0.007 [+0.003, +0.012] |
| City-level US census numbers (US test cities, word2vec, weight tuned on dev; `results/numeric_check.json`) | +0.007 [+0.004, +0.010] |
| Size, altitude, latitude, capital status | +0.002 [+0.001, +0.003] |
| Guidebook economy, food, safety, etiquette and transport, encyclopedia climate and transport, country age/culture, country road deaths | no clear effect |
| All text sources | +0.033 [+0.024, +0.043] |

Other findings: the user-listed sources alone score 0.767 vs 0.797 for the name's own vector in Numberbatch; of those, reviews are strongest alone (0.736), then landmarks (0.719), then traffic (0.680); ~1,000 words per city captures most of the signal (0.745 vs 0.752 at 3,000), while ≤300 words is no better than plain averaging; city-level census numbers help only at low weight (0.05–0.1), at 0.3 they hurt.

### 9c. Deployed method

`WordFit + name`: WordFit on all 14 scored text groups with the inverse-covariance (`lam = 0.3`) correction in Numberbatch space, plus 0.5 × the city-name vector. Test meaning scores 0.827 (Numberbatch), 0.810 (word2vec), 0.787 (GloVe). Use `evidence_only` / `--evidence` when the name vector may be misleading (`kyoto`).

## 10. Known limits of the data

- `reviews` are guidebook (Wikivoyage) descriptions, not real user reviews; editors are mostly positive and concise.
- One benchmark is LLM-written; the nickname benchmark is mostly US/Indian/British/Canadian cities.
- Nicknames were partly present in the text until sentences that could state one were removed (4.3% of text; scores dropped ≈0.01).
- Country-level features are noisy proxies for city-level reality; only 229 US cities have true city-level census data.
- WorldClim is 10-arc-minute resolution (coastal grids widened up to 2 cells).
- Name vectors are missing for 169 cities in word2vec and 155 more are excluded as unclean (English word or namesake ≥ ⅓ size). In Numberbatch, the deployed space, 1,068 cities have no name vector and 1,426 are usable, so `+ name` applies to only 1,569 of the 2,637 cities and name-match scores are computed over 1,426; `paris` vs Paris, Tennessee is resolved by population (`runner_up`), not by semantics.
- `run.sh` documents steps as they were run; it has not been executed end-to-end from an empty folder.
