#!/usr/bin/env bash
# Full pipeline. Downloads ~3 GB; public APIs throttle, so collection takes 2-3 hours. Every collector resumes.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data/raw/geonames data/raw/worldclim data/processed results/logs
[ -d .venv ] || { uv venv --python 3.12 .venv; uv pip install --python .venv/bin/python -r pyproject.toml; }
py=.venv/bin/python; get() { [ -s "$2" ] || curl -fsSL --retry 10 -o "$2" "$1"; }
$py -c "import nltk; nltk.download('wordnet', quiet=True)"
gd=https://github.com/piskvorky/gensim-data/releases/download; gn=https://download.geonames.org/export/dump
get $gd/word2vec-google-news-300/word2vec-google-news-300.gz data/raw/w2v.gz
get $gd/glove-wiki-gigaword-300/glove-wiki-gigaword-300.gz data/raw/glove.gz
get https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/numberbatch-en-19.08.txt.gz data/raw/numberbatch.gz
get $gn/cities15000.zip data/raw/cities15000.zip; unzip -qo data/raw/cities15000.zip -d data/raw/geonames
get $gn/countryInfo.txt data/raw/geonames/countryInfo.txt; get $gn/admin1CodesASCII.txt data/raw/geonames/admin1.txt
for v in bio srad wind vapr; do get https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_$v.zip data/raw/worldclim/$v.zip; unzip -qo data/raw/worldclim/$v.zip -d data/raw/worldclim; done
$py src/build_spaces.py glove w2v numberbatch
$py src/collect.py country climate acs voyage voyage2 wiki
$py src/nicknames.py; $py src/features.py; $py src/encode.py geo; $py src/build_spaces.py mpnet
$py src/sweep_wordfit.py; $py src/sweep2.py; $py src/sweep_spaces.py; $py src/sweep_weights.py   # dev cities
$py src/final.py w2v glove numberbatch; $py src/check_nicknames.py; $py src/check_numeric.py; $py src/check_yours.py; $py src/ablate.py   # test cities, analysis
$py src/cityvec.py build
