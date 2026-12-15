"""Rewrites the main results table in README.md, docs/PAPER.md and docs/paper.tex from results/final.json, between the
table:main markers, so the numbers in the documents cannot drift from the results file. Run from the project root."""
import json, re
F = json.load(open("results/final.json")); NB = F["numberbatch"]; REF = "City name's own vector"
NA = {"WordFit + name", REF}                                          # name match is not defined for these two (the name vector is the target)
rows = sorted(NB, key=lambda n: -NB[n]["meaning"])


def cells(n):
    g = lambda sp: f"{F[sp][n]['meaning']:.3f}" if n in F[sp] else "-"
    d = NB[n].get("vs " + REF); gain = "-" if d is None else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
    return [n, g("w2v"), g("glove"), g("numberbatch"), f"{NB[n]['assoc']:.3f} / {NB[n]['nick']:.3f}", gain, "n/a" if n in NA else f"{NB[n]['MRR']:.2f}"]


def md():
    h = ["Method", "Meaning, word2vec", "Meaning, GloVe", "Meaning, Numberbatch", "Associations / nicknames (Numberbatch)", "Gain over the name's own vector (Numberbatch, 95% CI)", "Name match, MRR (Numberbatch)"]
    out = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    for n in rows:
        c = cells(n); c[0] = c[0] if n != "WordFit + name" else c[0]; out.append("| " + " | ".join(c) + " |")
    return "\n".join(out)


def tex():
    esc = lambda s: s.replace("%", "\\%").replace("_", "\\_")
    out = []
    for n in rows:
        c = [esc(x).replace("-", "--") if x == "-" else esc(x) for x in cells(n)]
        c[3] = "\\textbf{%s}" % c[3] if n == "WordFit + name" else c[3]; out.append(" & ".join(c) + " \\\\")
    return "\n".join(out)


def sub(path, body, c0, c1):
    s = open(path).read(); pat = re.compile(re.escape(c0) + r".*?" + re.escape(c1), re.S)
    assert pat.search(s), (path, c0); open(path, "w").write(pat.sub(lambda m: c0 + "\n" + body + "\n" + c1, s, count=1))


for p in ("README.md", "docs/PAPER.md"): sub(p, md(), "<!-- table:main -->", "<!-- /table:main -->")
sub("docs/paper.tex", tex(), "% table:main", "% /table:main")
print("tables rewritten from results/final.json")
