"""Trained contenders (PyTorch).

CityLens  (new architecture)
    city = sum_g gate_g * sum_w  ppmi(city,g,w) * salience_g(w) * v_w   +  numbers @ anchors
  * the output is always a positive combination of ordinary word vectors, so it cannot leave the word space;
  * salience(w) is a small net over the word's own vector + (idf, is-it-a-concept), so it generalises to unseen words;
  * numeric attributes enter through "anchor" word directions initialised from hand-written words and then tuned.
  Training signal is self-supervised: hide random evidence groups and predict, with a plain dot product against
  ordinary word vectors, the distinctive concept words of the hidden groups.  Optional second loss: match the city
  name's own vector (InfoNCE), weight `name`.

MLP       standard baseline: pooled features -> name vector with InfoNCE.
Gloss map reverse dictionary: learn encoder(definition) -> word vector on WordNet, apply to city documents.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from lib import GROUPS, unit
from methods import whitener, weights, verbalise, ANCHORS, design, solve_ridge

dev = "cuda" if torch.cuda.is_available() else "cpu"


def tens(x): return torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)


def sparse(W):
    W = W.tocoo(); return torch.sparse_coo_tensor(np.stack([W.row, W.col]), W.data, W.shape, dtype=torch.float32, device=dev).coalesce()


class CityLens(nn.Module):
    def __init__(self, D, groups, kind, num, salience=True, white=0.):
        super().__init__()
        self.groups, self.num, self.sal = groups, num, salience
        W = {g: weights(D, g, kind) for g in groups}
        l2 = {g: np.maximum(np.linalg.norm(W[g] @ D.E, axis=1), 1e-6) for g in groups}
        self.W = {g: sparse(W[g].multiply(1 / l2[g][:, None])) for g in groups}
        self.A = tens(whitener(D, white)) if white else None             # WordFit start: solve, don't average
        self.E = tens(D.E); d = self.E.shape[1]
        self.feat = torch.cat([self.E * 17.3, tens(D.idf)[:, None] - 4, tens(D.lc)[:, None] * 2 - 1], 1)
        self.net = nn.Sequential(nn.Linear(d + 2, 64), nn.GELU(), nn.Dropout(.2), nn.Linear(64, len(groups)))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)      # start = plain PPMI pooling
        self.gate = nn.Parameter(torch.zeros(len(groups)))
        A = np.zeros((len(D.num_names), d))
        for j, k in enumerate(D.num_names):
            for sgn, s in zip((1, -1), ANCHORS.get(k, ("", ""))):
                v = [D.V[D.ix[w]] for w in s.split() if w in D.ix]
                if v: A[j] += sgn * unit(np.mean(v, 0))
        self.N, self.A0, self.dA = tens(D.N), tens(A), nn.Parameter(torch.zeros(len(A), d)); self.ngate = nn.Parameter(torch.tensor(-2.))

    def parts(self):
        s = self.net(self.feat).clamp(-4, 4).exp() if self.sal else None
        X = []
        for j, g in enumerate(self.groups):
            x = torch.sparse.mm(self.W[g], self.E * s[:, j:j + 1] if self.sal else self.E)
            x = x - x.mean(0)
            if self.A is not None: x = F.normalize(x @ self.A, dim=-1, eps=1e-4) * (x.abs().sum(1, keepdim=True) > 0)
            X.append(x * self.gate[j].exp())
        if self.num: X.append(self.N @ (self.A0 + self.dA) * self.ngate.exp())
        return torch.stack(X)                                                       # [groups(+num), cities, d]


def citylens(groups=GROUPS, kind="ppmi+c.1", num=True, name=0., ground=1., steps=250, lr=3e-3, tau=.07, wd=1e-2, anchor=1e-3,
             salience=True, seeds=1, keep=None, white=0., nword=15000):
    def fit(D, tr):
        out = 0
        tgt = [weights(D, g, "ppmi+c0") for g in groups]
        use = np.argsort(-np.asarray(sum(tgt).sum(0)).ravel())[:nword]; tgt = [t[:, use] for t in tgt]
        freq = np.maximum(np.asarray(sum(tgt).mean(0)).ravel(), 1e-6); tgt = [sparse(t.multiply(1 / np.maximum(np.asarray(t.sum(1)), 1e-6))) for t in tgt]   # distinctive CONCEPT words
        T, t_tr = tens(D.T - D.T[tr].mean(0)), torch.tensor(tr, device=dev)
        has = torch.stack([torch.sparse.sum(t, 1).to_dense() > 0 for t in tgt]).float()
        for seed in range(seeds):
            torch.manual_seed(seed); m = CityLens(D, groups, kind, num, salience, white).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            logscale = torch.tensor(np.log(1 / tau), device=dev); prior = tens(np.log(freq)); Ew = m.E[torch.tensor(use, device=dev)]
            for _ in range(steps):
                m.train(); X = m.parts(); G = len(groups)
                see = torch.rand(X.shape[0], X.shape[1], device=dev) < torch.rand(1, X.shape[1], device=dev) * .6 + .3
                z = F.normalize((X * see[..., None]).sum(0)[t_tr], dim=-1); loss = anchor * 0.
                if ground:
                    hid = (~see[:G]).float() * has; hid = hid / hid.sum(0).clamp(min=1)
                    b = t_tr[torch.randperm(len(t_tr), device=dev)[:384]]; pos = F.normalize((X * see[..., None]).sum(0)[b], dim=-1)
                    lp = F.log_softmax(pos @ Ew.T * logscale.exp() * .7 + prior, -1)
                    y = sum(hid[g, b][:, None] * torch.index_select(tgt[g], 0, b).to_dense() for g in range(G))
                    loss = loss - ground * (y * lp).sum(1).mean()
                if name:
                    L = z @ F.normalize(T[t_tr], dim=-1).T * logscale.exp(); lab = torch.arange(len(z), device=dev)
                    loss = loss + name * (F.cross_entropy(L, lab) + F.cross_entropy(L.T, lab)) / 2
                loss = loss + anchor * (m.dA ** 2).sum()
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            m.eval()
            with torch.no_grad(): out = out + F.normalize(m.parts().sum(0), dim=-1).cpu().numpy()
            if keep is not None: keep.append(m)
        return unit(out)
    return fit


def mlp(steps=400, lr=1e-3, tau=.07, hid=1024, drop=.4, enc=None, seeds=1, **kw):
    def fit(D, tr):
        X = tens(design(D, enc=enc, **kw)); X = X - X[tr].mean(0); T = tens(D.T - D.T[tr].mean(0)); T = F.normalize(T, dim=-1); out = 0
        for s in range(seeds):
            torch.manual_seed(s)
            m = nn.Sequential(nn.Dropout(drop / 2), nn.Linear(X.shape[1], hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, T.shape[1])).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.05); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            for _ in range(steps):
                b = torch.tensor(np.random.default_rng(_ + 999 * s).choice(tr, min(512, len(tr)), False), device=dev)
                z = F.normalize(m(X[b]), dim=-1); L = z @ T[b].T / tau; lab = torch.arange(len(b), device=dev)
                loss = (F.cross_entropy(L, lab) + F.cross_entropy(L.T, lab)) / 2 + (1 - (z * T[b]).sum(1)).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            m.eval()
            with torch.no_grad(): out = out + F.normalize(m(X), dim=-1).cpu().numpy()
        return unit(out)
    return fit


def gloss_map(Z, groups=GROUPS, lam=30., skip=.5):
    """Z: loaded enc_*.npz. Map learnt on ~50k dictionary definitions only - never on a city."""
    def fit(D, tr):
        c = D.__dict__.setdefault("cache", {})
        if ("gloss", lam) not in c:
            X, Y = tens(Z["gloss_vec"]), tens(D.V[Z["gloss_wid"]]); mx, my = X.mean(0), Y.mean(0); X = X - mx
            M = torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], device=dev), X.T @ (Y - my)).cpu().numpy(); c["gloss", lam] = M
        M = c["gloss", lam]; P = 0
        for g in groups:
            x = Z["g_" + g]; h = np.abs(x).sum(1) > 0; x = np.where(h[:, None], x - x[h].mean(0), 0); P = P + unit(x @ M) * h[:, None]
        return unit(P)
    return fit
