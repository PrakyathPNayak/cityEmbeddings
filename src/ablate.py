"""Which data is worth collecting?  Analysis on all benchmark cities (the method is fixed and untrained, so there is
nothing to overfit); every difference is a paired bootstrap over cities."""
import copy, json
from lib import *; from methods import *
from ablate_util import bundle, diff
from census import ACS_ANCHORS as A

D = load("w2v", "nonick"); out = {}


def run(P, D=D): return bundle(D, P, "all")


def line(sec, name, m, d=None):
    out.setdefault(sec, {})[name] = {**{k: round(float(m[k]), 4) for k in ("meaning", "assoc", "nick", "MRR", "H@10") if not (sec.startswith("acs") and k in ("MRR", "H@10"))}, **({"diff": [round(float(x), 4) for x in d]} if d else {})}
    print(f"{name:34s} meaning={m['meaning']:.3f} assoc={m['assoc']:.3f} nick={m['nick']:.3f} MRR={m['MRR']:.3f}" + (f"   d={d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]" if d else ""), flush=True)


W = lambda groups=GROUPS, **k: wordfit(groups=groups, **k)(D, None)
print("== evidence groups"); full, pf = run(W()); line("groups", "all text", full)
um, pu = run(W(USER_GROUPS)); line("groups", "your text (landmarks+reviews+traffic)", um, diff(pu, pf))
print("-- each group alone")
for g in GROUPS: m, p = run(W([g])); line("alone", g, m)
print("-- add ONE group to your text")
for g in EXTRA_GROUPS: m, p = run(W(USER_GROUPS + [g])); line("add", g, m, diff(p, pu))
print("-- remove one group from everything")
for g in GROUPS: m, p = run(W([x for x in GROUPS if x != g])); line("remove", g, m, diff(p, pf))

print("== numeric attributes, verbalised"); N = D.num_names
sets = {"age (country)": ["c_age_65up", "c_age_0_14"],
        "culture (country)": [k for k in N if k.startswith("c_rel") or k in ("c_migrant_pct", "c_ethnic_diversity")],
        "traffic (country road deaths)": ["c_road_deaths"], "economy/safety (country)": ["c_log_gdp_pc", "c_gini", "c_log_homicide", "c_pm25", "c_internet_pct"],
        "climate (city)": [k for k in N if k.startswith("k_")], "size/altitude/latitude/capital (city)": ["log_pop", "abs_lat", "elevation", "is_capital"], "all numeric": N}
for n, ks in sets.items():
    v = verbalise(D, ks); m, _ = run(v); m2, p2 = run(unit(W(USER_GROUPS) + .1 * v)); line("num_alone", n, m); line("num_add", "your text + " + n, m2, diff(p2, pu))

print("== real CITY-level census data (US cities only)")
us = np.array([i for i, r in enumerate(D.rec) if r["acs"]]); X = np.array([[D.rec[i]["acs"][k] for k in A] for i in us]); X = ((X - X.mean(0)) / X.std(0)).clip(-4, 4)
vec = lambda s: unit(np.mean([D.V[D.ix[w]] for w in s.split() if w in D.ix], 0)) if s else np.zeros(D.V.shape[1])
M = np.array([vec(h) - vec(l) for h, l in A.values()]); names = list(A)
DU = copy.copy(D); s = set(us); DU.gold = {b: {c: w for c, w in g.items() if c in s} for b, g in D.gold.items()}; DU.split = {c: v for c, v in D.split.items() if c in s}
def put(v, base=None):
    P = np.zeros_like(D.T, float); P[us] = v if base is None else unit(base[us] + .1 * v); return P
def us_run(P): return run(P, DU)
for b, n in (("assoc", 0), ("nick", 0)): print(b, "US cities with benchmark:", len(DU.gold[b]))
for label, base in (("your text", W(USER_GROUPS)), ("all text", W())):
    mb, pb = us_run(base); line("acs", label, mb)
    for pre, nm in (("age_", "age"), ("cul_", "culture"), ("tra_", "traffic"), ("eco_", "economy"), ("", "all")):
        j = [i for i, k in enumerate(names) if k.startswith(pre)]; v = unit(X[:, j] @ M[j])
        if label == "your text": line("acs_alone", nm, us_run(put(v))[0])
        m, p = us_run(put(v, base)); line("acs", f"{label} + census {nm}", m, diff(p, pb))
    sh = [us_run(put(unit(X[np.random.default_rng(q).permutation(len(us))] @ M), base))[0]["meaning"] for q in range(20)]
    print(f"   shuffled-census control: {np.mean(sh):.3f} +- {np.std(sh):.3f}"); out["acs"][label + " + SHUFFLED census (control)"] = {"meaning": round(float(np.mean(sh)), 4), "sd": round(float(np.std(sh)), 4)}

print("== how much text per city?")
import scipy.sparse as sp
for n in (30, 100, 300, 1000, 3000):
    r = np.random.default_rng(0); DS = copy.copy(D); DS.cache = {}; tot = sum(D.B[g] for g in USER_GROUPS); k = np.asarray(tot.sum(1)).ravel(); f = np.minimum(1, n / np.maximum(k, 1)); DS.B = {}
    for g in USER_GROUPS: b = D.B[g].tocoo(); DS.B[g] = sp.csr_matrix((r.binomial(b.data.astype(int), f[b.row]).astype(float), (b.row, b.col)), shape=b.shape)
    m, _ = evaluate(DS, wordfit(groups=USER_GROUPS)(DS, None), "all"); m0, _ = evaluate(DS, pool_avg("ppmi", USER_GROUPS)(DS, None), "all"); line("volume", f"{n} words: wordfit", m); line("volume", f"{n} words: average", m0)
json.dump(out, open("results/ablations.json", "w"), indent=1)
