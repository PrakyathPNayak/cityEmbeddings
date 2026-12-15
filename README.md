# City semantics

## Problem

Generate one embedding vector per city such that the vector:

1. lives in the same word-embedding space as an existing embedding model, so it can be compared
   directly with ordinary words by dot product, and
2. sits at a point that faithfully represents the general consensus about what that city means
   to people.

The task is difficult because there is no direct label for the meaning of a city, the meaning has
several facets, and a city name token in a pretrained space is often missing, ambiguous (an ordinary
English word) or captured by another sense of the word.

## First approach and why it was not enough

The naive plan was to take a general description of the city, remove stop words, look up the
embeddings of the remaining words and average them to get a centroid. This was too poor an estimate:
a general description does not carry enough detail to judge a city, generic words dominate the
average, and the shared direction of all word vectors swamps the distinctive ones.

## Approach

Build the pipeline from real public datasets instead of generated data. Synthetic data would take
too long to construct and would encode the assumptions used to generate it as bias; real data is
more chaotic and noisy but exposes problems that actually occur. Dataset candidates were gathered by
asking several free web-based AI services the same prompt with LLM agents, then cherry-picking the
ones that fit.

The work proceeds in stages: data collection, feature processing with name and place masking,
turning numeric attributes into word directions, untrained pooling baselines, WordFit, trained
contenders, independent meaning benchmarks, ablations and a reusable embedder.

## Status

Data collection and experiments in progress.
