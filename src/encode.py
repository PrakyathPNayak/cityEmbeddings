"""Frozen sentence-encoder features: per-city per-group document embeddings, the encoder's own embedding of every
benchmark word and city name, and WordNet glosses (definition -> word pairs used to pre-train the mappers)."""
import json, sys
import numpy as np
from sentence_transformers import SentenceTransformer
from nltk.corpus import wordnet as wn
from lib import Data, GROUPS

MODEL = "sentence-transformers/all-mpnet-base-v2"


def chunks(t, size=170, most=6):
    w = t.split(); c = [" ".join(w[i:i + size]) for i in range(0, len(w), size)] or [""]
    return [c[int(i)] for i in np.linspace(0, len(c) - 1, min(most, len(c)))]


def main(mask):
    m = SentenceTransformer(MODEL, device="cuda", model_kwargs={"torch_dtype": "float16"}); m.max_seq_length = 256
    enc = lambda x: m.encode(x, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    D = Data("w2v", mask); out = {}
    for g in GROUPS:
        txt, own = [], []
        for i, r in enumerate(D.rec):
            t = r[mask].get(g, "")
            if len(t) > 40:
                for c in chunks(t): txt.append(c); own.append(i)
        Z = np.zeros((len(D.cities), 768), np.float32); np.add.at(Z, own, enc(txt))
        out["g_" + g] = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9); print(g, len(txt), flush=True)
    if mask == "geo":
        out["names"] = enc(list(D.cities))
        pool = sorted({w for b in D.gold.values() for ws in b.values() for w in ws})
        out["pool"] = np.array(pool); out["pool_vec"] = enc([str(D.words[w]) for w in pool])
        gl, wid = [], []
        for s in wn.all_synsets():
            if s.lexname() == "noun.location" and s.instance_hypernyms(): continue      # no real places, no leakage
            for l in s.lemmas()[:2]:
                w = l.name().lower().replace("_", " ")
                if w in D.ix and D.ix[w] < 80_000 and wn.synsets(l.name(), s.pos())[:1] == [s]:    # dominant sense only
                    gl.append(s.definition() + (" " + "; ".join(s.examples()[:2]) if s.examples() else "")); wid.append(D.ix[w])
        names = {c.lower() for c in D.cities}
        keep = [i for i, w in enumerate(wid) if D.words[w] not in names]
        out["gloss_vec"] = enc([gl[i] for i in keep]); out["gloss_wid"] = np.array([wid[i] for i in keep])
        print("glosses", len(keep))
    np.savez(f"data/processed/enc_{mask}.npz", **out)


for k in sys.argv[1:] or ["geo"]: main(k)
