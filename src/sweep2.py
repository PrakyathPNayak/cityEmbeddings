"""Second dev sweep: fairness controls for whitening, combinations, and CityLens started from WordFit."""
import time
from sweep import *
import sweep
W = wordfit()
show("wordfit", oof(D, W))
show("whitened raw name", oof(D, whitened(raw_name()))); show("whitened ridge", oof(D, whitened(ridge(3.)))); show("whitened gloss", oof(D, whitened(gloss_map(Z))))
for kw in (dict(verb=.15), dict(verb=.3)): show(f"wordfit {kw}", oof(D, wordfit(**kw)))
for w in (.3, .6): show(f"wordfit+gloss {w}", oof(D, blend([W, whitened(gloss_map(Z))], [1, w])))
for w in (.3, .6): show(f"wordfit+ridge {w}", oof(D, blend([W, ridge(3.)], [1, w])))
for w in (.3, .6, 1): show(f"wordfit+raw name {w} (known city)", oof(D, blend([W, whitened(raw_name())], [1, w])))
# encoder space with the same correction
Ep = Z["pool_vec"]; G = Z["gloss_vec"]; C = np.cov(G.T); C /= np.trace(C) / len(C); A = np.linalg.inv(C + np.eye(len(C)))
show("enc docs whitened", 0 * D.T, scorer=enc_scorer(enc_docs() @ A), target=False)
for kw in (dict(ground=1., name=0.), dict(ground=1., name=.3), dict(ground=1., name=1.), dict(ground=0., name=1.), dict(ground=1., name=.3, kind="ppmi"), dict(ground=1., name=1., kind="ppmi")):
    t = time.time(); P = oof(D, citylens(white=1., **kw)); show(f"citylens white {kw}", P); print(f"   {time.time()-t:.0f}s")
    Q = unit(P) + unit(oof(D, W)); show("     + wordfit", Q)
