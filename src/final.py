"""Line-up scored on the TEST cities, with every sentence that could state a nickname removed from the evidence.
Settings come from the dev sweeps (results/logs). Second scoring: the first one (results/final_v1_before_leak_fix.json) had nickname
sentences in the text and a split that differed between spaces. Nothing was re-tuned; tuned evidence weights were dropped."""
import sys, json, gc
import numpy as np
from lib import *; from methods import *; from neural import citylens, mlp
from ablate_util import diff, bundle

path, out = "results/final.json", {}
YOURS = ["c_age_65up", "c_age_0_14", "c_road_deaths", "c_migrant_pct", "c_ethnic_diversity", "c_rel_muslim", "c_rel_christian", "c_rel_hindu", "c_rel_buddhist", "c_rel_jewish", "c_rel_unaffiliated"]


def lineup(sp):
    lam = {"w2v": 1., "glove": .3, "numberbatch": .3}[sp]
    WF, CL = wordfit(lam=lam), citylens(white=1., name=.3, kind="ppmi")
    L = {"City name's own vector": raw_name(), "Always the mean city": centroid(), "Numbers as words only": verbal(), "Average, plain": pool_avg("mean"),
         "Average, tf-idf": pool_avg("tfidf"), "Average, PPMI": pool_avg("ppmi"), "kNN cities": knn(), "Ridge regression": ridge(3.),
         "Anchored ridge": anchored_ridge(3.), "MLP + contrastive": mlp(), "CityLens (trained)": CL, "WordFit": WF, 
         "WordFit, only the data you listed": lambda D, tr: unit(wordfit(lam=lam, groups=USER_GROUPS)(D, tr) + .1 * verbalise(D, YOURS)),
         "WordFit + CityLens": blend([WF, CL], [1, 1]), "WordFit + name": blend([WF, raw_name()], [1, .5])}
    if sp == "glove": L.pop("CityLens (trained)"); L.pop("WordFit + CityLens"); L.pop("MLP + contrastive")
    return L


for sp in sys.argv[1:]:
    D = load(sp, "nonick"); R, per = {}, {}
    for n, f in lineup(sp).items():
        P = oof(D, f); R[n], per[n] = bundle(D, P, "test"); m = R[n]
        for ref in ("City name's own vector", "Average, PPMI"):
            if ref in per and n != ref: m["vs " + ref] = diff(per[n], per[ref])
        print(f"{sp:12s}{n:28s}" + " ".join(f"{k}={m[k]:.3f}" for k in ("meaning", "assoc", "nick", "MRR", "H@1", "H@10")) +
              "".join(f"  vs {r.split()[0]} {m['vs '+r][0]:+.3f}[{m['vs '+r][1]:+.3f},{m['vs '+r][2]:+.3f}]" for r in ("City name's own vector", "Average, PPMI") if "vs " + r in m), flush=True)
    if sp == "w2v":                                                  # stress tests
        for n in ("Ridge regression", "WordFit"): R[n + " | country held out"], _ = bundle(D, oof(D, lineup(sp)[n], by="country"), "test")
        for n in ("Ridge regression", "WordFit"): print(n, "country held out", {k: round(R[n + " | country held out"][k], 3) for k in ("meaning", "MRR")})
    out[sp] = R; json.dump(out, open(path, "w"), indent=1, default=float); del D; gc.collect()
