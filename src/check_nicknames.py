"""Is the nickname benchmark copied from the evidence? Re-score the frozen methods with nickname sentences removed."""
import gc, json
from lib import *; from methods import *; from ablate_util import bundle
w = json.load(open("results/weights.json")); out = {}


def gap(a, b, k, n=3000):
    c = sorted(a[k]); d = np.array([a[k][x] - b[k][x] for x in c]); bs = np.random.default_rng(0).choice(d, (n, len(d))).mean(1); return [float(d.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]


for sp, lam in (("w2v", 1.), ("numberbatch", .3)):
    for mask in ("geo", "nonick"):
        D = Data(sp, mask); per = {}
        for n, f in {"City name's own vector": raw_name(), "Average, PPMI": pool_avg("ppmi"), "WordFit": wordfit(lam=lam), "WordFit, weighted": wordfit(lam=lam, rel=w["rel"], gw=w["gw"]),
                     "WordFit weighted + name": blend([wordfit(lam=lam, rel=w["rel"], gw=w["gw"]), raw_name()], [1, .5])}.items():
            m, per[n] = bundle(D, oof(D, f), "test"); r = {k: round(m[k], 4) for k in ("meaning", "assoc", "nick", "MRR")}
            for k in ("assoc", "nick"): r["gap_" + k] = gap(per[n], per["City name's own vector"], k); r["vs_avg_" + k] = gap(per[n], per["Average, PPMI"], k) if "Average, PPMI" in per else None
            out[f"{sp}|{mask}|{n}"] = r; f3 = lambda g: f"{g[0]:+.3f}[{g[1]:+.3f},{g[2]:+.3f}]" if g else "-"
            print(f"{sp:12s}{mask:7s}{n:26s} assoc={r['assoc']:.3f} nick={r['nick']:.3f} MRR={r['MRR']:.3f} | vs name: assoc {f3(r['gap_assoc'])} nick {f3(r['gap_nick'])} | vs avg: assoc {f3(r['vs_avg_assoc'])} nick {f3(r['vs_avg_nick'])}", flush=True)
        if mask == "nonick" and sp == "w2v":                         # do the data recommendations survive?
            from ablate_util import diff
            base = bundle(D, wordfit(groups=USER_GROUPS)(D, None), "all")
            for g in EXTRA_GROUPS:
                m, p = bundle(D, wordfit(groups=USER_GROUPS + [g])(D, None), "all"); d = diff(p, base[1]); out[f"add|{g}"] = d; print(f"   your text + {g:10s} {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]", flush=True)
            m, p = bundle(D, wordfit()(D, None), "all"); d = diff(p, base[1]); out["add|all"] = d; print(f"   base {base[0]['meaning']:.3f}; all text {m['meaning']:.3f} {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]")
        del D; gc.collect()
json.dump(out, open("results/nickname_check.json", "w"), indent=1)
