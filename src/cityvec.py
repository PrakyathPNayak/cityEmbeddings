"""Use the winning method.

  python src/cityvec.py build                    fit background statistics, write data/processed/{model,city_vectors}.npz
  python src/cityvec.py words Kyoto Detroit      ordinary words nearest to a city
  python src/cityvec.py cities romantic canals   cities nearest to ordinary words

  ... add --evidence to leave the city's own name vector out (better for hijacked names such as Kyoto -> treaty)

  from cityvec import CityVec
  m = CityVec(); v = m.embed({"landmarks": "...", "reviews": "...", "traffic": "..."}, name="Kyoto")
v is a unit vector in ConceptNet Numberbatch space: compare it with any word by dot product with m.vec("temple").
Mask the city's own name in your texts only if you want to TEST the method; in production leave everything in.
"""
import sys
import numpy as np
from lib import Data, GROUPS, unit
from methods import whitener, wordfit, raw_name

MODEL, VECS, SPACE, LAM, NAME = "data/processed/model.npz", "data/processed/city_vectors.npz", "numberbatch", .3, .5


def build():
    D = Data(SPACE, "geo"); A = whitener(D, LAM); o = {}
    for g in GROUPS:                                                  # background: what is normal for a city text?
        B = D.B[g]; t = np.asarray(B.sum(0)).ravel() ** .75; o["tot_" + g] = t / t.sum()
        X, h = _pool(B, o["tot_" + g], D.E); o["mean_" + g] = X[h].mean(0)
    T = D.T[D.clean]; P = wordfit(lam=LAM)(D, None)
    np.savez(MODEL, words=D.words, V=D.V.astype(np.float32), keep=D.keep, A=A, name_mean=T.mean(0), pmean=P[D.clean].mean(0), **o)
    known = raw_name()(D, None); has = D.tid >= 0
    Q = unit(P - P[D.clean].mean(0)) + NAME * has[:, None] * unit(known - T.mean(0))
    np.savez(VECS, cities=D.cities, vectors=unit(Q).astype(np.float32), evidence_only=P.astype(np.float32))
    m = CityVec(); c = [D.cix[x] for x in ("Kyoto", "Detroit", "Las Vegas", "Nairobi")]        # single-city path == batch path?
    for i in c: print(D.cities[i], "single vs batch cosine", round(float(m.embed(D.rec[i]["geo"]) @ unit(P - P[D.clean].mean(0))[i]), 4))


def _pool(B, tot, E):
    n = np.maximum(np.asarray(B.sum(1)).ravel(), 1); C = B.tocoo(); W = C.copy()
    W.data = np.maximum(np.log(C.data / n[C.row] / np.maximum(tot[C.col], 1e-12)), 0) * C.data / (C.data + 1.); W = W.tocsr()
    s = np.asarray(W.sum(1)).ravel(); return W @ E / np.maximum(s, 1e-9)[:, None], s > 0


class CityVec:
    def __init__(self):
        self.m = dict(np.load(MODEL)); self.words, self.V = self.m["words"], self.m["V"]; self.ix = {w: i for i, w in enumerate(self.words)}
        self.pos = {k: j for j, k in enumerate(self.m["keep"])}; self.E = self.V[self.m["keep"]]; self.case = np.zeros((len(self.words), 2))

    def vec(self, word): return self.V[self.ix[word.lower()]]

    def embed(self, texts, name=None):
        """texts: {group: text}; groups are lib.GROUPS (landmarks, reviews, traffic, about, food ...). Any subset works."""
        import scipy.sparse as sp
        from collections import Counter
        p = 0
        for g in GROUPS:
            c = Counter(self.pos[t] for t in Data.tokens(self, texts.get(g, "")) if t in self.pos)
            if not c: continue
            B = sp.csr_matrix((np.array(list(c.values()), float), ([0] * len(c), list(c))), shape=(1, len(self.E)))
            X, h = _pool(B, self.m["tot_" + g], self.E)
            if h[0]: p = p + unit((X[0] - self.m["mean_" + g]) @ self.m["A"])
        if np.ndim(p) == 0: raise ValueError("no usable words in the supplied texts")
        p = unit(unit(p) - self.m["pmean"])
        if name and name.lower() in self.ix: p = unit(p + NAME * unit(self.vec(name) - self.m["name_mean"]))
        return p


def common():
    """For display only: everyday nouns and adjectives, so lists show meanings, not place names or connectives."""
    from nltk.corpus import wordnet as wn
    out = set()
    for w in map(str, np.load("data/processed/w2v.npz")["words"][:40000]):
        l = [(x.count(), s.pos(), s.lexname()) for s in wn.synsets(w) for x in s.lemmas() if x.name() == w]
        if l and max(l, key=lambda t: t[0])[1] in "nas" and max(l, key=lambda t: t[0])[2] != "noun.location": out.add(w)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "build": build(); sys.exit()
    ev = "--evidence" in sys.argv; sys.argv = [a for a in sys.argv if a != "--evidence"]
    z = np.load(VECS); C, Q = z["cities"], z["evidence_only" if ev else "vectors"]; m = np.load(MODEL); W, V = m["words"], m["V"]; ix = {w: i for i, w in enumerate(W)}
    if sys.argv[1] == "words":
        ok = [ix[w] for w in common() if w in ix]; S = Q @ V[ok].T; mu, sd = S.mean(0), S.std(0)      # relative to the other cities
        for c in sys.argv[2:]:
            s = (S[list(C).index(c)] - mu) / (sd + .02); print(f"{c}: " + ", ".join(str(W[ok[i]]) for i in np.argsort(-s)[:14]))
    else:
        q = unit(sum(V[ix[w]] for w in sys.argv[2:])); print(", ".join(C[np.argsort(-(Q @ q))[:12]]))
