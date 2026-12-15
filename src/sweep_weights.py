"""Evidence weighting for WordFit, tuned on DEV cities only: reliability shrinkage, then one greedy pass over groups."""
from lib import *; from methods import *
import json
D = load()
def sc(**k): return evaluate(D, wordfit(**k)(D, None))[0]
def show(n, m): print(f"{n:34s}" + " ".join(f"{a}={m[a]:.3f}" for a in ("meaning", "assoc", "nick", "MRR", "H@1", "H@10")), flush=True)
for r in (0, 30, 100, 300, 1000): show(f"rel {r}", sc(rel=r))
best = max((0, 30, 100, 300, 1000), key=lambda r: sc(rel=r)["meaning"]); gw = {g: 1. for g in GROUPS}; cur = sc(rel=best, gw=gw)
for sweep in range(2):
    for g in GROUPS:
        for f in (0., .5, 2.):
            t = {**gw, g: gw[g] * f}; m = sc(rel=best, gw=t)
            if m["meaning"] > cur["meaning"] + .0005: cur, gw = m, t
    show(f"pass {sweep}", cur); print(gw)
json.dump({"rel": best, "gw": gw}, open("results/weights.json", "w"))
