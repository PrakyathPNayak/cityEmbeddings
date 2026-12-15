"""Baseline: embed the cleaned (nonick-masked) city descriptions directly with a sentence encoder (all-mpnet-base-v2),
score in the encoder's own space with the same meaning metric on the TEST cities. No fitting, nothing tuned on test.
Needs data/processed/enc_nonick.npz (python src/encode.py nonick) and enc_geo.npz (benchmark word and city name vectors)."""
import json
import numpy as np
from lib import *
from ablate_util import bundle, diff

D = load("w2v", "nonick"); N = dict(np.load("data/processed/enc_nonick.npz")); G = dict(np.load("data/processed/enc_geo.npz"))
pool = {w: i for i, w in enumerate(G["pool"])}
scorer = lambda P: (lambda U: lambda c, w: U[c] @ G["pool_vec"][[pool[x] for x in w]].T)(unit(P))
GR = [g for g in GROUPS]


def docs(groups):
    P = 0
    for g in groups:
        x = N["g_" + g]; h = np.abs(x).sum(1) > 0; P = P + np.where(h[:, None], x - x[h].mean(0), 0)
    return unit(P)


name = unit(G["names"] - G["names"].mean(0)); out, per = {}, {}
rows = {"mpnet: city name only": name, "mpnet: cleaned descriptions": docs(GR),
        "mpnet: cleaned descriptions, only the data you listed": docs(USER_GROUPS)}
for a in (.3, .5, 1.): rows[f"mpnet: descriptions + {a} x name"] = unit(docs(GR) + a * name)
for n, P in rows.items():
    m, p = evaluate(D, P, "test", scorer=scorer(P), target=False); cs = [c for c, s in D.split.items() if s == "test"]
    per[n] = {b: dict(zip([c for c in cs if c in D.gold[b]], p[b])) for b in D.gold}; out[n] = {k: float(v) for k, v in m.items()}
for n in out:
    if n != "mpnet: city name only": out[n]["vs mpnet name"] = diff(per[n], per["mpnet: city name only"])
    print(f"{n:55s} meaning={out[n]['meaning']:.3f} assoc={out[n]['assoc']:.3f} nick={out[n]['nick']:.3f}" +
          ("  vs name %+.3f[%+.3f,%+.3f]" % tuple(out[n]["vs mpnet name"]) if "vs mpnet name" in out[n] else ""))
ref = json.load(open("results/final.json"))
out["reference (results/final.json, own spaces)"] = {f"{sp} | {n}": ref[sp][n]["meaning"] for sp in ref for n in ("City name's own vector", "Average, PPMI", "WordFit", "WordFit + name") if n in ref[sp]}
for k, v in out["reference (results/final.json, own spaces)"].items(): print(f"{k:55s} meaning={v:.3f}")
json.dump(out, open("results/enc_baseline.json", "w"), indent=1)
