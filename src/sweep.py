"""Development sweep. Looks at DEV cities only; every choice in the final line-up must come from here."""
import sys, time, json
import numpy as np
from lib import *; from methods import *; from neural import *

D = load(); Z = dict(np.load("data/processed/enc_geo.npz")); pool = {w: i for i, w in enumerate(Z["pool"])}
enc = {g: Z["g_" + g] for g in GROUPS}
hits = sum((b.tocsr() for b in D.B.values()))
leak = [D.cities[i] for i in range(len(D.cities)) if D.tid[i] in set(D.keep[hits[i].indices])]
print("cities whose own name token is in their evidence bag:", len(leak), leak[:10], flush=True)


def enc_scorer(P): U = unit(P); return lambda c, w: U[c] @ Z["pool_vec"][[pool[x] for x in w]].T


def enc_docs(groups=GROUPS, name=0.):
    P = 0
    for g in groups:
        x = enc[g]; h = np.abs(x).sum(1) > 0; P = P + np.where(h[:, None], x - x[h].mean(0), 0)
    P = unit(P); n = Z["names"] - Z["names"].mean(0); return P + name * unit(n)


def show(n, P, **k):
    m, _ = evaluate(D, P, **k); print(f"{n:34s}" + " ".join(f"{a}={m[a]:.3f}" for a in ("meaning", "assoc", "nick", "MRR", "H@1", "H@10") if a in m), flush=True); return m


if __name__ == "__main__":
    for a in ("raw name", "ppmi", "ppmi+c.5", "ppmi+c.2", "ppmi+c.1", "ppmi+c0"):
        show(a, oof(D, raw_name() if a == "raw name" else pool_avg(a)))
    for a in (.3, .6): show(f"ppmi+c.2 + verbal {a}", oof(D, verbal_pool(a, kind="ppmi+c.2")))
    show("gloss map", oof(D, gloss_map(Z)))
    for w in (.3, .6, 1.): show(f"ppmi+c.2 + gloss {w}", oof(D, blend([pool_avg("ppmi+c.2"), gloss_map(Z)], [1, w])))
    show("ridge enc", oof(D, ridge(1., enc=enc, pool=False))); show("ridge enc+pool", oof(D, ridge(3., enc=enc)))
    show("mlp pool", oof(D, mlp())); show("mlp pool+enc", oof(D, mlp(enc=enc)))
    print("-- encoder space"); n = dict(target=False)
    show("enc name only (knows the city)", 0 * D.T, scorer=enc_scorer(Z["names"]), **n)
    show("enc masked docs", 0 * D.T, scorer=enc_scorer(enc_docs()), **n)
    show("enc masked docs + name", 0 * D.T, scorer=enc_scorer(enc_docs(name=.7)), **n)
    print("-- CityLens")
    t = time.time()
    show("citylens ground", oof(D, citylens())); print(time.time() - t)
    show("citylens no salience", oof(D, citylens(salience=False)))
    show("citylens ground+name.3", oof(D, citylens(name=.3)))
    show("citylens name only", oof(D, citylens(name=1., ground=0.)))
