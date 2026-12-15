"""Stream the two public word-vector files and keep only what we need.

Space files: data/processed/{glove,w2v}.npz with `words` (lower-case, spaces for
phrases) and `vecs` (float32, raw - NOT normalised or centred).
Streaming matters: the full word2vec file is 3.4 GB in RAM.
"""
import gzip, re, sys
import numpy as np, pandas as pd

TOP = 100_000
cities = pd.read_csv("data/raw/geonames/cities15000.txt", sep="\t", header=None, quoting=3,
                     usecols=[1, 2, 14], names=["name", "ascii", "pop"], keep_default_na=False)
gold = [l.split("|")[0] for l in open("data/gold/associations.txt") if "|" in l and l[0] != "#"]
EXTRA = {n.lower() for n in cities.ascii} | {g.lower() for g in gold}
EXTRA |= {n[:-5] for n in EXTRA if n.endswith(" city")}


def save(name, words, vecs):
    np.savez(f"data/processed/{name}.npz", words=np.array(words), vecs=np.stack(vecs))
    print(name, len(words), flush=True)


def glove():
    words, vecs = [], []
    with gzip.open("data/raw/glove.gz", "rt", encoding="utf8") as f:
        next(f)
        for i, line in enumerate(f):
            w, rest = line.split(" ", 1)
            if (i < TOP and re.fullmatch(r"[a-z][a-z\-']+", w)) or w in EXTRA:
                words.append(w); vecs.append(np.array(rest.split(), dtype=np.float32))
    save("glove", words, vecs)


def w2v():
    # binary word2vec: cased, phrases joined by "_". The first (most frequent) casing wins,
    # except that for city names the Title_Case form wins ("Nice" the city, not "nice").
    words, vecs, idx, is_title = [], [], {}, {}
    with gzip.open("data/raw/w2v.gz", "rb") as f:
        n, d = map(int, f.readline().split())
        for i in range(n):
            b = bytearray()
            while (c := f.read(1)) != b" ":
                if c != b"\n": b += c
            raw = f.read(4 * d)
            w = b.decode("utf8", "ignore"); lw = w.lower().replace("_", " ")
            city = lw in EXTRA
            if not city and (i >= 3 * TOP or not re.fullmatch(r"[a-z][a-z\-' ]+", lw)): continue
            title = w == "_".join(p.capitalize() for p in w.split("_"))
            v = np.frombuffer(raw, dtype=np.float32).copy()
            if lw in idx:
                if city and title and not is_title[lw]:
                    vecs[idx[lw]] = v; is_title[lw] = True
                continue
            idx[lw] = len(words); is_title[lw] = title; words.append(lw); vecs.append(v)
    save("w2v", words, vecs)


def numberbatch():
    """ConceptNet Numberbatch, restricted to the word2vec vocabulary so that spaces are comparable."""
    want = {w.replace(" ", "_") for w in np.load("data/processed/w2v.npz")["words"]}; words, vecs = [], []
    with gzip.open("data/raw/numberbatch.gz", "rt", encoding="utf8") as f:
        next(f)
        for line in f:
            w, rest = line.split(" ", 1)
            if w in want: words.append(w.replace("_", " ")); vecs.append(np.array(rest.split(), dtype=np.float32))
    save("numberbatch", words, vecs)


def encoder(name, model):
    """A modern text encoder used as a dictionary: every vocabulary word is embedded on its own."""
    from sentence_transformers import SentenceTransformer
    from lib import load                                            # only words that occur as evidence or in a benchmark
    D = load(); z = D.words; evid = {str(w) for w in D.ewords} | {str(D.words[w]) for b in D.gold.values() for ws in b.values() for w in ws}; del D
    words = [str(w) for w in z if w in evid or w in EXTRA]
    m = SentenceTransformer(model, device="cuda", model_kwargs={"torch_dtype": "float16"}); m.max_seq_length = 16
    save(name, words, list(m.encode(words, batch_size=512, show_progress_bar=False).astype(np.float32)))


def mpnet(): encoder("mpnet", "sentence-transformers/all-mpnet-base-v2")


for s in sys.argv[1:] or ["glove", "w2v"]: globals()[s]()
