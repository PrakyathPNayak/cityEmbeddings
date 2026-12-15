"""Same evidence, same methods, different word spaces (dev cities)."""
import gc
from lib import *; from methods import *
import sys
for sp in sys.argv[1:] or ("w2v", "glove", "numberbatch", "mpnet"):
    D = Data(sp, "geo"); print(f"== {sp}: clean targets {D.clean.sum()}, benchmark words {sum(len(w) for g in D.gold.values() for w in g.values())}", flush=True)
    for n, f in {"raw name": raw_name(), "ppmi pool": pool_avg("ppmi"), "wordfit lam3": wordfit(3.), "wordfit lam1": wordfit(1.), "wordfit lam.3": wordfit(.3),
                 "wordfit lam.1": wordfit(.1), "ridge": ridge(3.), "wordfit+raw .5": blend([wordfit(1.), raw_name()], [1, .5])}.items():
        m, _ = evaluate(D, oof(D, f)); print(f"{n:20s}" + " ".join(f"{a}={m[a]:.3f}" for a in ("meaning", "assoc", "nick", "MRR", "H@1", "H@10")), flush=True)
    del D; gc.collect()
