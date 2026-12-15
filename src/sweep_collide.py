"""Case collisions: 'Shun' (a name) is looked up as the verb 'shun'. Diagnose, then test a targeted gate on DEV."""
from lib import *; from methods import *
import json
D = Data("numberbatch", "geo"); w = json.load(open("results/weights.json")); V = D.V
for c, probe in (("Kyoto", "forego"), ("Reykjavik", "currently"), ("Nairobi", "liquidity")):
    i = D.cix[c]; W = sum(weights(D, g, "ppmi") for g in GROUPS).tocsr()[i]; s = W.data * (D.E[W.indices] @ V[D.ix[probe]]); o = np.argsort(-s)[:8]
    print(c, probe, [(str(D.ewords[W.indices[j]]), round(float(D.lc[W.indices[j]]), 2), int(sum(D.B[g][i, W.indices[j]] for g in GROUPS))) for j in o])
from nltk.corpus import wordnet as wn
common = np.array([any(l.name() == x and not s.instance_hypernyms() for s in wn.synsets(str(x)) for l in s.lemmas()) for x in D.ewords])
lc0 = D.lc.copy()
for thr in (0, .1, .25, .5):
    D.cache = {}; gate = np.where(common & (lc0 < thr), 0., 1.); D.lc = gate                   # "+c0" multiplies weights by D.lc
    P = wordfit(lam=.3, kind="ppmi+c0", rel=w["rel"], gw=w["gw"])(D, None); m, _ = evaluate(D, P)
    print(f"drop colliding words with lower-case share < {thr}: n={int((gate == 0).sum())}", {k: round(m[k], 3) for k in ("meaning", "assoc", "nick", "MRR", "H@10")}, flush=True)
