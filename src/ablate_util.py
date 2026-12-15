import numpy as np
from lib import evaluate


def bundle(D, P, which):
    m, per = evaluate(D, P, which); cs = [c for c, s in D.split.items() if s == which or which == "all"]
    return {k: float(v) for k, v in m.items()}, {b: dict(zip([c for c in cs if c in D.gold[b]], per[b])) for b in D.gold}


def diff(a, b, sel=None, n=3000):
    """Meaning difference a-b with 95% CI: mean of the two benchmarks, resampling cities jointly."""
    cs = sorted({c for x in a.values() for c in x if sel is None or c in sel}); rng = np.random.default_rng(0)
    d = {k: np.array([a[k][c] - b[k][c] if c in a[k] else np.nan for c in cs]) for k in a}
    f = lambda i: float(np.mean([np.nanmean(d[k][i]) for k in d])); bs = [f(rng.integers(0, len(cs), len(cs))) for _ in range(n)]
    return [f(np.arange(len(cs))), *map(float, np.percentile(bs, [2.5, 97.5]))]
