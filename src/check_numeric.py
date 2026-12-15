"""Fair test of age / culture / traffic NUMBERS: weight tuned on dev cities, scored on test cities, shuffled control.
Nickname sentences are removed from the text throughout."""
import copy, gc, json
from lib import *; from methods import *; from ablate_util import bundle, diff
from census import ACS_ANCHORS as A


def score(D, P):
    m, per = evaluate(D, P, "test", target=False); cs = [c for c, s in D.split.items() if s == "test"]
    return m, {b: dict(zip([c for c in cs if c in D.gold[b]], per[b])) for b in D.gold}


WS = (0., .05, .1, .15, .2, .3, .4, .6); out = {}
for sp, lam in (("w2v", 1.), ("numberbatch", .3)):
    D = Data(sp, "nonick"); base = wordfit(lam=lam, groups=USER_GROUPS)(D, None)
    ks = ["c_age_65up", "c_age_0_14", "c_road_deaths", "c_migrant_pct", "c_ethnic_diversity"] + [k for k in D.num_names if k.startswith("c_rel")]
    us = np.array([i for i, r in enumerate(D.rec) if r["acs"]]); X = np.array([[D.rec[i]["acs"][k] for k in A] for i in us]); X = ((X - X.mean(0)) / X.std(0)).clip(-4, 4)
    vec = lambda s: unit(np.mean([D.V[D.ix[w]] for w in s.split() if w in D.ix], 0)) if s else np.zeros(D.V.shape[1])
    M = np.array([vec(h) - vec(l) for h, l in A.values()]); keep = [i for i, k in enumerate(A) if not k.startswith("eco_")]        # only age, culture, traffic
    def census(perm=None, j=keep): P = np.zeros_like(base); P[us] = unit(X[perm if perm is not None else slice(None)][:, j] @ M[j]); return P
    DU = copy.copy(D); s = set(us); DU.gold = {b: {c: w for c, w in g.items() if c in s} for b, g in D.gold.items()}; DU.split = {c: v for c, v in D.split.items() if c in s}
    for name, DD, v, ctrl in (("country-level age+culture+traffic, all cities", D, verbalise(D, ks), None), ("city-level census age+culture+traffic, US", DU, census(), census)):
        n = {w: {b: sum(DD.split[c] == w for c in DD.gold[b]) for b in DD.gold} for w in ("dev", "test")}
        dev = {w: evaluate(DD, unit(base + w * v), "dev", target=False)[0]["meaning"] for w in WS}; w = max(dev, key=dev.get)
        (m0, p0), (m1, p1) = score(DD, base), score(DD, unit(base + w * v))
        r = dict(dev={str(k): round(float(x), 4) for k, x in dev.items()}, weight=w, n=n, text=m0["meaning"], plus=m1["meaning"], diff=diff(p1, p0))
        print(f"{sp} | {name}\n   cities {n}\n   dev by weight {r['dev']} -> {w}\n   TEST text {m0['meaning']:.3f} -> {m1['meaning']:.3f}  {r['diff'][0]:+.3f} [{r['diff'][1]:+.3f},{r['diff'][2]:+.3f}]", flush=True)
        if ctrl:
            for ww in sorted({w, .3}):
                real = evaluate(DD, unit(base + ww * v), "all", target=False)[0]["meaning"]
                sh = [evaluate(DD, unit(base + ww * ctrl(np.random.default_rng(q).permutation(len(us)))), "all", target=False)[0]["meaning"] for q in range(40)]
                r[f"control_{ww}"] = [float(real), float(np.mean(sh)), float(np.std(sh))]; print(f"   weight {ww}: real census {real:.3f} vs shuffled {np.mean(sh):.3f} +- {np.std(sh):.3f} (all US cities)")
        out[f"{sp}|{name}"] = r
    # the row for exactly the data the user listed
    P = unit(base + out[f"{sp}|country-level age+culture+traffic, all cities"]["weight"] * verbalise(D, ks)); m, _ = bundle(D, P, "test"); out[f"{sp}|your data"] = m
    print(f"   {sp} YOUR DATA ONLY, test: meaning={m['meaning']:.3f} assoc={m['assoc']:.3f} nick={m['nick']:.3f} MRR={m['MRR']:.3f}", flush=True); del D, DU; gc.collect()
json.dump(out, open("results/numeric_check.json", "w"), indent=1)
