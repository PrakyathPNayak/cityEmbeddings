"""Contender methods. Each is fit(D, train_idx) -> P [n_cities, d]: a vector for EVERY city, of which only the
held-out fold is kept by `oof`, so no city is ever scored with a model that saw its own name vector."""
import numpy as np
from lib import GROUPS, USER_GROUPS, unit

# ---------------------------------------------------------------- evidence pooling
def weights(D, g, kind):
    if "+c" in kind:                                                 # concept gate: e.g. "ppmi+c.1" keeps 10% of a proper name
        kind, eps = kind.split("+c"); return weights(D, g, kind).multiply((float(eps) + (1 - float(eps)) * D.lc)[None]).tocsr()
    B = D.B[g]
    if kind == "mean": return B
    if kind == "tfidf":
        W = B.copy(); W.data = np.log1p(W.data); return W.multiply(D.idf[None]).tocsr()
    if kind == "ppmi":                                               # how much MORE than other cities is the word used?
        tot = np.asarray(B.sum(0)).ravel() ** .75; tot = tot / tot.sum()
        rs = np.asarray(B.sum(1)).ravel(); C = B.tocoo(); W = C.copy()
        p = (C.data / np.maximum(rs[C.row], 1)) / np.maximum(tot[C.col], 1e-12)
        W.data = np.maximum(np.log(np.maximum(p, 1e-12)), 0) * C.data / (C.data + 1.); return W.tocsr()     # shrink one-off words
    raise ValueError(kind)


def pooled(D, kind="ppmi", groups=GROUPS):
    """{group: [n, d]} centred, unit-norm group vectors, living in the word space."""
    key = ("pool", kind)
    cache = D.__dict__.setdefault("cache", {})
    out = {}
    for g in groups:
        if key + (g,) not in cache:
            W = weights(D, g, kind); X = unit(W @ D.E); has = np.asarray(W.sum(1)).ravel() > 0
            X[has] -= X[has].mean(0); cache[key + (g,)] = unit(X) * has[:, None]
        out[g] = cache[key + (g,)]
    return out


def pool_avg(kind="ppmi", groups=GROUPS, w=None):
    def fit(D, tr):
        X = pooled(D, kind, groups)
        return unit(sum((w or {}).get(g, 1.) * X[g] for g in groups))
    return fit


# ---------------------------------------------------------------- numbers -> words
ANCHORS = {  # numeric feature: (words for a high value, words for a low value)
    "log_pop": ("metropolis crowded skyscrapers bustling", "town small quiet village"),
    "abs_lat": ("cold winter northern", "tropical equatorial"), "elevation": ("mountain altitude highland", "coastal seaside port"),
    "is_capital": ("government parliament embassies", ""), "c_age_65up": ("elderly retirees aging", "young youthful"),
    "c_age_0_14": ("young children youthful", "elderly aging"), "c_migrant_pct": ("immigrants multicultural cosmopolitan expatriates", "homogeneous"),
    "c_road_deaths": ("traffic chaotic dangerous", "orderly safe"), "c_internet_pct": ("modern technology", "rural"),
    "c_pm25": ("pollution smog", "clean"), "c_gini": ("inequality slums", "egalitarian"), "c_log_gdp_pc": ("wealthy expensive luxury", "poverty slums cheap"),
    "c_log_tourist_arrivals": ("tourists tourism", "remote"), "c_log_homicide": ("crime violence dangerous", "safe peaceful"),
    "c_rel_muslim": ("mosque islam minarets", ""), "c_rel_hindu": ("hindu temple", ""), "c_rel_buddhist": ("buddhist temple monks", ""),
    "c_rel_christian": ("church cathedral", ""), "c_rel_jewish": ("jewish synagogue", ""), "c_rel_unaffiliated": ("secular", "religious pilgrims"),
    "c_ethnic_diversity": ("diverse multicultural", "homogeneous"), "k_temp": ("hot tropical", "cold snow"), "k_temp_max": ("heat desert", "cool"),
    "k_temp_min": ("warm tropical", "winter snow ice"), "k_rain": ("rain humid monsoon", "desert dry arid"), "k_rain_season": ("monsoon", ""),
    "k_sun": ("sunny sunshine", "cloudy rain"), "k_wind": ("wind windy", ""), "k_vapour": ("humid tropical", "dry")}


def verbalise(D, names=None):
    cache = D.__dict__.setdefault("cache", {})
    if "verb" not in cache or names:
        A = np.zeros((len(D.num_names), D.V.shape[1]))
        for j, k in enumerate(D.num_names):
            if names and k not in names: continue
            hi, lo = ANCHORS.get(k, ("", ""))
            v = lambda s: unit(np.mean([D.V[D.ix[w]] for w in s.split() if w in D.ix], 0)) if s else 0
            A[j] = v(hi) - v(lo)
        X = unit(D.N @ A)
        if names: return X
        cache["verb"] = X
    return cache["verb"]


def verbal(): return lambda D, tr: verbalise(D)


def verbal_pool(a=.5, groups=GROUPS, kind="ppmi"):
    f = pool_avg(kind, groups)
    return lambda D, tr: unit(f(D, tr) + a * verbalise(D))


# ---------------------------------------------------------------- references
def centroid(): return lambda D, tr: np.repeat(D.T[tr].mean(0)[None], len(D.cities), 0) + 1e-6 * np.random.default_rng(0).normal(size=D.T.shape)


def raw_name():
    """Not a held-out method: the city name's own vector (mean of its tokens when it has none)."""
    def fit(D, tr):
        P = D.T.copy()
        for i in np.where(D.tid < 0)[0]:
            v = [D.V[D.ix[t]] for t in D.cities[i].lower().split() if t in D.ix]
            P[i] = unit(np.mean(v, 0)) if v else D.T.mean(0)
        return P
    return fit


# ---------------------------------------------------------------- linear maps
def design(D, groups=GROUPS, kind="ppmi", num=True, enc=None, pool=True):
    X = list(pooled(D, kind, groups).values()) if pool else []
    if num: X.append(D.N * .15)
    if enc is not None: X += [enc[g] for g in groups]
    return np.hstack(X)


def solve_ridge(X, Y, lam):                                           # dual form: n < d
    K = X @ X.T; return X.T @ np.linalg.solve(K + lam * np.eye(len(K)), Y)


def ridge(lam=3., **kw):
    def fit(D, tr):
        X = design(D, **kw); mx, my = X[tr].mean(0), D.T[tr].mean(0)
        return (X - mx) @ solve_ridge(X[tr] - mx, D.T[tr] - my, lam) + my
    return fit


def anchored_ridge(lam=3., c=.3, groups=GROUPS, num=True, kind="ppmi"):
    """Ridge that shrinks towards `plain pooled average` instead of towards zero: with little evidence for a
    correction the output stays the (already word-space) average of the evidence words."""
    def fit(D, tr):
        prior = c * (sum(pooled(D, kind, groups).values()) / len(groups) + (.5 / len(groups)) * verbalise(D)) * len(groups) ** .5
        X = design(D, groups, kind, num); mx, my = X[tr].mean(0), D.T[tr].mean(0); pm = prior[tr].mean(0)
        R = D.T[tr] - my - (prior[tr] - pm)
        return (X - mx) @ solve_ridge(X[tr] - mx, R, lam) + my + prior - pm
    return fit


def knn(k=10, t=.1, **kw):
    def fit(D, tr):
        X = unit(design(D, **kw)); S = X @ X[tr].T; S[tr, np.arange(len(tr))] = -9
        P = np.zeros_like(D.T, float)
        for i in range(len(S)):
            j = np.argpartition(-S[i], k)[:k]; a = np.exp((S[i, j] - S[i, j].max()) / t); P[i] = a @ D.T[tr[j]] / a.sum()
        return P
    return fit


def blend(fits, ws):
    """Sum of centred, unit-length predictions."""
    def fit(D, tr):
        P = 0
        for f, w in zip(fits, ws):
            X = unit(f(D, tr)); P = P + w * unit(X - X[tr].mean(0))
        return P
    return fit


def oof(D, fit, by="city", seed=0):
    P = np.zeros((len(D.cities), D.T.shape[1]))
    for tr, te in D.folds(by=by, seed=seed): P[te] = fit(D, tr)[te]
    return P


# ---------------------------------------------------------------- WordFit (new): solve for the vector instead of averaging
def whitener(D, lam=1.):
    c = D.__dict__.setdefault("cache", {})
    if ("A", lam) not in c:
        C = D.E - D.E.mean(0); C = C.T @ C / len(C); C /= np.trace(C) / len(C); c["A", lam] = np.linalg.inv(C + lam * np.eye(len(C)))
    return c["A", lam]


def whitened(fit, lam=1.):
    """Same correction applied to any other method - the fair control for WordFit."""
    def f(D, tr): X = unit(fit(D, tr)); return unit((X - X[tr].mean(0)) @ whitener(D, lam))
    return f


def wordfit(lam=1., kind="ppmi", groups=GROUPS, gw=None, sharpen=0., rel=0., verb=0.):
    """p_city = argmin_p  sum_w f_w (p.v_w - y_cw)^2 + lam |p|^2,   y_cw = distinctiveness of word w in the city.
    The output is the point of the word space from which ordinary words LOOK as distinctive as they are in the
    evidence. Closed form: pooled average times (C + lam I)^-1 with C the covariance of the evidence words.
    `sharpen` re-weights each word by exp(sharpen * cos(word, first-pass city vector)): words that agree with the
    city's overall theme count more, strays count less. No training, no city-name vectors used."""
    def fit(D, tr):
        A = whitener(D, lam); c = D.__dict__.setdefault("cache", {})
        def one(g, P0=None):
            W = weights(D, g, kind)
            if P0 is not None:
                W = W.tocoo(); s = np.empty(W.nnz)
                for a in range(0, W.nnz, 500_000):
                    b = slice(a, a + 500_000); s[b] = np.einsum("ij,ij->i", D.E[W.col[b]], P0[W.row[b]])
                W.data = W.data * np.exp(sharpen * s); W = W.tocsr()
            n = np.asarray(W.sum(1)).ravel(); X = W @ D.E / np.maximum(n, 1e-9)[:, None]; h = n > 0
            X[h] -= X[h].mean(0); X = X @ A
            nt = np.asarray(D.B[g].sum(1)).ravel()                   # reliability: thin evidence gets less say
            return unit(X) * (h * (nt / (nt + rel) if rel else 1.))[:, None]
        tot = lambda P0=None: unit(sum((gw or {}).get(g, 1.) * one(g, P0) for g in groups))
        key = ("wf", lam, kind, tuple(groups), str(gw), sharpen, rel)
        if key not in c:
            P = tot()
            if sharpen: X = P @ np.linalg.inv(A); P = tot(unit(X))
            c[key] = P
        P = c[key]
        return unit(P + verb * verbalise(D)) if verb else P
    return fit
