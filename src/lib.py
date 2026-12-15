"""Dataset assembly, evaluation and shared maths."""
import json, re
import numpy as np, scipy.sparse as sp
from collections import Counter

SEED = 0
USER_GROUPS = ["landmarks", "reviews", "traffic"]                     # text the user said they have
EXTRA_GROUPS = ["about", "food", "economy", "safety", "culture",       # candidate extra data points (text)
                "w_lead", "w_history", "w_culture", "w_economy", "w_climate", "w_traffic"]
GROUPS = USER_GROUPS + EXTRA_GROUPS
STOP = set("""a an the and or but if of to in on at by for from with without into onto over under as is are was were be been being
it its this that these those there here he she they them his her their we us our you your i my me not no nor so than then too very
can could will would shall should may might must do does did done have has had having which who whom whose what when where why how
all any both each few more most other some such only own same s t also one two three four five first second new many much well
about after before between during through up down out off again just now get around see go next near away use take made make""".split())


def unit(X, axis=-1):
    return X / np.maximum(np.linalg.norm(X, axis=axis, keepdims=True), 1e-9)


def ambiguous(name):
    """City names that are also ordinary English words (nice, reading, mobile): their vector is not the city's."""
    from nltk.corpus import wordnet as wn
    n = name.lower().replace(" ", "_")
    return any(l.name() == n for s in wn.synsets(n) for l in s.lemmas())


NICK = re.compile(r"nicknam|known (?:\w+ )?(?:as|for being)|dubbed|also called|called the|referred to as|moniker|sobriquet|epithet|slogan|motto|"
                  r"\b[Tt]he (?:[A-Z]\w+ ){1,3}(?:City|Capital|Town)\b|\b[A-Z]\w+ (?:City|Town)\b|\b(?:City|Town|Capital|Land|Queen|Pearl|Jewel|Gateway|Venice|Paris) (?:of|to)\b|"
                  r"\b(?:capital|city) of (?:the )?\w+", 0)


def no_nicknames(text, nick_words=()):
    """Remove every sentence that could state a nickname, plus any sentence holding two of the city's nickname words."""
    keep = []
    for s in re.split(r"(?<=[.!?;])\s+", text):
        if NICK.search(s) or len(set(re.findall(r"[a-z]+", s.lower())) & set(nick_words)) >= 2: continue
        keep.append(s)
    return " ".join(keep)


class Data:
    def __init__(self, space="w2v", mask="geo", min_cities=3):
        z = np.load(f"data/processed/{space}.npz")
        self.words, self.V = z["words"], unit(z["vecs"])
        self.ix = {w: i for i, w in enumerate(self.words)}
        D = json.load(open("data/processed/cities.json"))
        self.cities = np.array(sorted(D)); self.rec = [D[c] for c in self.cities]; n = len(self.cities)
        self.cix = {c: i for i, c in enumerate(self.cities)}
        self.country = np.array([r["country"] for r in self.rec]); self.mask = mask
        self.case = np.zeros((len(self.words), 2))                     # [lower-case, total] occurrences of each word
        if mask == "nonick":                                          # control: could the nickname benchmark be copied from the text?
            nk = json.load(open("data/gold/nicknames.json")); a = b = 0
            for c, r in zip(self.cities, self.rec):
                r[mask] = {g: no_nicknames(t, nk.get(c, ())) for g, t in r["geo"].items()}
                a += sum(map(len, r["geo"].values())); b += sum(map(len, r[mask].values()))
            print(f"nickname filter removed {1 - b / a:.1%} of the text")
        # --- bag of words per group (greedy 3/2/1-gram lookup so "opera house" is one unit)
        rows = {g: ([], [], []) for g in GROUPS}
        for i, r in enumerate(self.rec):
            for g in GROUPS:
                cnt = Counter(self.tokens(r[mask].get(g, "")))
                rows[g][0].extend([i] * len(cnt)); rows[g][1].extend(cnt.keys()); rows[g][2].extend(cnt.values())
        B = {g: sp.csr_matrix((np.array(v, float), (r, c)), shape=(n, len(self.words))) for g, (r, c, v) in rows.items()}
        df = np.asarray((sum(B.values()) > 0).sum(0)).ravel()
        self.keep = np.where(df >= min_cities)[0]                      # vocabulary actually used as evidence
        self.B = {g: b[:, self.keep].tocsr() for g, b in B.items()}
        self.E = self.V[self.keep]; self.ewords = self.words[self.keep]
        self.idf = np.log(n / df[self.keep])
        self.lc = (self.case[:, 0] / np.maximum(self.case[:, 1], 1))[self.keep]   # 1 = concept, 0 = proper name
        # --- numerics, standardised, missing = 0 + indicator-free (imputed at the mean)
        self.num_names = sorted(self.rec[0]["num"])
        X = np.array([[np.nan if r["num"].get(k) is None else r["num"][k] for k in self.num_names] for r in self.rec], float)
        self.N = np.nan_to_num((X - np.nanmean(X, 0)) / (np.nanstd(X, 0) + 1e-9)).clip(-4, 4)
        # --- targets: the city name's own vector; `clean` = usable for training / retrieval
        self.tid = np.array([self.ix.get(c.lower(), -1) for c in self.cities])
        self.clean = np.array([t >= 0 and not ambiguous(c) and r["runner_up"] < .33 * r["pop"]
                               for t, c, r in zip(self.tid, self.cities, self.rec)])
        self.T = np.where(self.tid[:, None] >= 0, self.V[self.tid], 0)
        self.gold = self._gold()

    def tokens(self, text):
        out = []
        for sent in re.split(r"[^\w\s'\-]+", text):
            o = [re.sub(r"'s$|^'|'$", "", x) for x in sent.split()]; t = [x.lower() for x in o]; i = 0
            while i < len(t):
                for k in (3, 2, 1):
                    w = " ".join(t[i:i + k])
                    if len(t) - i >= k and w in self.ix and (k == 1 or not set(w.split()) & STOP):
                        if w not in STOP and len(w) > 2 and not w.isdigit():
                            out.append(self.ix[w]); self.case[self.ix[w]] += (o[i:i + k] == t[i:i + k], 1)
                        i += k; break
                else: i += 1
        return out

    def _gold(self):
        """{benchmark: {city index: [word ids]}}, split by CITY into dev (used to choose) and test (reported once)."""
        a = {}
        for l in open("data/gold/associations.txt"):
            if l[0] != "#" and "|" in l:
                c, w = l.strip().split("|"); a[c] = [x.replace("-", " ") for x in w.split()]
        out = {}
        for name, d in (("assoc", a), ("nick", json.load(open("data/gold/nicknames.json")))):
            out[name] = {self.cix[c]: sorted({self.ix[w] for w in ws if w in self.ix} - {self.tid[self.cix[c]]})
                         for c, ws in d.items() if c in self.cix}
            out[name] = {c: w for c, w in out[name].items() if w}
        allc = sorted({c for d in out.values() for c in d})
        fixed = json.load(open("data/gold/split.json"))              # one split for every word space
        self.split = {c: fixed.get(str(self.cities[c]), "dev") for c in allc}
        return out

    def folds(self, k=5, by="city", seed=SEED):
        """Held-out city folds over ALL cities. by='country' keeps whole countries together."""
        rng = np.random.default_rng(seed); n = len(self.cities)
        if by == "city": f = rng.permutation(n) % k
        else:
            u = np.unique(self.country); rng.shuffle(u); load = np.zeros(k); m = {}
            for c in sorted(u, key=lambda c: -(self.country == c).sum()): j = load.argmin(); m[c] = j; load[j] += (self.country == c).sum()
            f = np.array([m[c] for c in self.country])
        for j in range(k): yield np.where((f != j) & self.clean)[0], np.where(f == j)[0]


def auc(pos, neg):
    r = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="stable")) + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def meaning(S, gold, cities, full=False):
    """S[city, word] scores. c2w: are the city's words ranked above other cities' words (hub words removed by
    column-centring)? w2c: does the word retrieve its cities? The first is an AUC, the second a
    mean percentile; chance = .5 for both. Returned per city."""
    cities = [c for c in cities if c in gold]
    pool = sorted({w for c in cities for w in gold[c]}); pi = {w: j for j, w in enumerate(pool)}
    M = S(np.array(cities), np.array(pool)); M = M - M.mean(0)
    L = np.zeros(M.shape, bool)
    for i, c in enumerate(cities): L[i, [pi[w] for w in gold[c]]] = True
    c2w = np.array([auc(M[i][L[i]], M[i][~L[i]]) for i in range(len(cities))])
    R = M.argsort(0).argsort(0) / (len(cities) - 1)                    # percentile of each city for each word
    w2c = np.array([R[i][L[i]].mean() for i in range(len(cities))])
    return (c2w + w2c) / 2


def evaluate(D, P, which="dev", scorer=None, target=True):
    """P: out-of-fold city vectors. Returns dict of metrics + per-city arrays for paired bootstrap."""
    U = unit(P); S = scorer or (lambda c, w: U[c] @ D.V[w].T)
    cs = [c for c, s in D.split.items() if s == which or which == "all"]
    per = {b: meaning(S, g, cs) for b, g in D.gold.items()}
    m = {b: v.mean() for b, v in per.items()}; m["meaning"] = (m["assoc"] + m["nick"]) / 2
    if target:
        c = np.where(D.clean)[0]; mu = D.T[c].mean(0)
        G = unit(unit(P[c]) - unit(P[c]).mean(0)) @ unit(D.T[c] - mu).T
        rank = (G > np.diag(G)[:, None]).sum(1) + 1
        per["rr"] = 1 / rank
        m |= {"MRR": per["rr"].mean(), "H@1": (rank == 1).mean(), "H@10": (rank <= 10).mean(), "medrank": float(np.median(rank)),
              "cos": float((unit(P[c]) * unit(D.T[c])).sum(1).mean())}
    return m, per


def boot(a, b, n=4000, seed=0):
    """Paired bootstrap of mean(a-b): (diff, lo, hi)."""
    d = a - b; r = np.random.default_rng(seed).choice(d, (n, len(d))).mean(1)
    return d.mean(), *np.percentile(r, [2.5, 97.5])


def load(space="w2v", mask="geo"):
    """Data with a pickle cache (parsing takes ~50 s)."""
    import os, pickle
    p = f"data/processed/data_{space}_{mask}.pkl"
    if os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime("data/processed/cities.json"): return pickle.load(open(p, "rb"))
    D = Data(space, mask); pickle.dump(D, open(p, "wb")); return D
