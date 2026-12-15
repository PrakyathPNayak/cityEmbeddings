# Decisions and why

| # | Decision | Why |
|---|---|---|
| 1 | Measure *meaning* separately from *name matching* | word2vec and GloVe place `kyoto` next to "protocol, emissions, treaty". Regressing onto the name vector therefore teaches the wrong thing for exactly the cities whose name was hijacked. |
| 2 | Two meaning benchmarks | `associations.txt` (163 cities) was written by the LLM before any method ran. `nicknames.json` (331 cities) is human-written: Wikipedia lists and Wikidata. Neither is ever used for training. |
| 3 | Split benchmark cities into dev and test, fixed in `data/gold/split.json` | All choices were made on dev. The split first differed between word spaces, so it is now a file and the final table was re-scored. |
| 4 | Real data instead of generated data | Invented age or traffic numbers could only return what we assumed when inventing them. Text is Wikivoyage/Wikipedia; numbers are World Bank, CIA Factbook, WorldClim and, for US cities, the Census. |
| 5 | Wikivoyage See/Do text stands in for reviews | Openly licensed and covers 2,637 cities. It is edited and mostly positive, so real reviews will be noisier. |
| 6 | Mask city names, derived and foreign forms, countries, demonyms and regions | Otherwise "Parisian" or "Wien" gives the answer away. Audit: 11 cities keep a trace, all very short names. Leaving place names in did not raise the score (.807 vs .808, measured before row 12). |
| 7 | Match places by coordinates, state or GeoNames ID, never by name | An early build gave Paris the nicknames of Paris, Tennessee. |
| 8 | Drop ambiguous names from name matching | `nice`, `bath`, `mobile`, plus names shared with a namesake at least a third as large. They stay in the meaning tests. |
| 9 | WordFit: solve for the vector instead of averaging | See README. The whitening control shows the same correction *lowers* the score of other methods, so the gain is not a property of the metric. |
| 10 | ConceptNet Numberbatch as the output space | Best meaning score of four spaces on dev. Ordinary words and cities share it. |
| 11 | Recommend WordFit + name, not WordFit + CityLens | Higher meaning score in every space tested, and no training. Use the CityLens blend to tell cities apart. |
| 12 | Remove sentences that could state a nickname before scoring | Nicknames are a benchmark, and introductions often say "nicknamed the Steel City". Removing them cut nickname scores by about .02 and the Numberbatch lead of WordFit alone to a tie. The lead over averaging and the lead of WordFit + name survived. |
| 13 | No tuned weights per evidence type | They helped on dev (.786 to .798), but were tuned while nicknames were in the text. Without those sentences they gained nothing. |
| 14 | Small weight for numbers | At weight 0.3, census data looked useless. Tuned on dev (0.05 to 0.1) it adds +.007 on US test cities, and beats shuffled census data. |

## Tried and rejected

| Idea | Result (dev) |
|---|---|
| CityLens, a new trained network (learned word salience + hidden-evidence prediction) | Best at name matching when blended, never better than WordFit on meaning |
| Ridge, anchored ridge, kNN, MLP + contrastive | Learn "which region is this", lose meaning |
| Dictionary map (WordNet definition -> word vector) | .734; adds nothing once blended |
| Modern sentence encoder as the word space (mpnet) | .772 with WordFit; weak at telling cities apart (MRR .13) |
| Down-weighting proper names | Lowers both scores |
| Re-weighting words by agreement with the city's theme | Lowers both scores |
| Dropping names that collide with English words ("Shun") | .824 vs .826 |
