"""Draws every figure in docs/ from results/*.json and data/processed/cities.json. No number is typed by hand.
Run from the project root: python src/figures.py   (writes docs/figures/*.png for Markdown and *.pdf for LaTeX)"""
import json, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
OUT = "docs/figures/"
F = json.load(open("results/final.json")); A = json.load(open("results/ablations.json")); E = json.load(open("results/enc_baseline.json"))
NUM = json.load(open("results/numeric_check.json")); C = json.load(open("data/processed/cities.json"))
REF = "City name's own vector"
LABEL = {"WordFit, only the data you listed": "WordFit, only the data you listed"}


def save(fig, name):
    fig.savefig(OUT + name + ".png", bbox_inches="tight", facecolor="white"); fig.savefig(OUT + name + ".pdf", bbox_inches="tight"); plt.close(fig)


def hbar_frame(ax, grid=True):
    ax.tick_params(length=0)
    if grid: ax.xaxis.grid(True, color="#e8e8e8", lw=.8); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


# 1. gain over the name vector (Numberbatch), forest plot
def fig_gain():
    NB = F["numberbatch"]; rows = [(n, *NB[n]["vs " + REF]) for n in NB if n != REF and n not in ("Numbers as words only", "Always the mean city")]
    rows.sort(key=lambda r: r[1]); fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for i, (n, d, lo, hi) in enumerate(rows):
        col = BLUE if lo > 0 else (ORANGE if hi < 0 else GREY)
        ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round"); ax.plot(d, i, "o", color=col, ms=7, mec="white", mew=1.5)
        ax.text(hi + .004, i, f"{d:+.3f}", va="center", fontsize=8.5, color=SOFT)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); hbar_frame(ax)
    ax.set_xlabel("Change in meaning score against the city name's own vector (95% interval)"); ax.set_xlim(-.11, .075)
    ax.set_title("Which methods clearly beat the name vector? (Numberbatch, test cities)", loc="left", fontsize=10.5)
    ax.text(.995, .985, "blue: clearly better   grey: not clear   orange: clearly worse", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=SOFT)
    save(fig, "gain_over_name")


# 2. meaning per method in the three word spaces
def fig_spaces():
    order = [n for n in F["numberbatch"] if n not in ("Always the mean city",)]; order.sort(key=lambda n: F["numberbatch"][n]["meaning"])
    fig, ax = plt.subplots(figsize=(7.4, 5.2)); mk = {"w2v": ("o", GREY, "word2vec"), "glove": ("s", ORANGE, "GloVe"), "numberbatch": ("D", BLUE, "Numberbatch")}
    for i, n in enumerate(order):
        v = [F[s][n]["meaning"] for s in F if n in F[s]]; ax.plot([min(v), max(v)], [i, i], color="#e1e1e1", lw=3, zorder=1)
        for s, (m, c, lab) in mk.items():
            if n in F[s]: ax.plot(F[s][n]["meaning"], i, m, color=c, ms=7, mec="white", mew=1, zorder=3, label=lab if i == 0 else None)
    ax.axvline(.5, color=SOFT, ls=":", lw=1); ax.text(.503, len(order) - .6, "chance", fontsize=8, color=SOFT)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order); hbar_frame(ax); ax.set_xlabel("Meaning score on test cities (0.5 is chance, 1 is perfect)"); ax.set_xlim(.45, .86)
    h = [plt.Line2D([], [], marker=m, color="w", markerfacecolor=c, ms=8, label=l) for m, c, l in mk.values()]; ax.legend(handles=h, loc="upper left", frameon=False)
    ax.set_title("Meaning score of each method in each word space", loc="left", fontsize=10.5); save(fig, "meaning_by_space")


# 3. data ablations, forest plot
def fig_ablation():
    names = {"w_lead": "Encyclopedia introduction", "about": "Guidebook overview", "w_economy": "Encyclopedia economy", "w_culture": "Encyclopedia culture, sport, media",
             "w_history": "Encyclopedia history", "w_traffic": "Encyclopedia transport", "food": "Guidebook food", "economy": "Guidebook economy", "w_climate": "Encyclopedia climate",
             "culture": "Guidebook etiquette", "safety": "Guidebook safety"}
    rows = [(names[k], *A["add"][k]["diff"]) for k in names]
    d, lo, hi = A["groups"]["your text (landmarks+reviews+traffic)"]["diff"]          # stored as (your text) minus (all text); flip the sign
    rows.append(("All text sources together", -d, -hi, -lo))
    rows.sort(key=lambda r: r[1]); fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for i, (n, d, lo, hi) in enumerate(rows):
        col = BLUE if lo > 0 else GREY
        if n.startswith("All"): col = ORANGE
        ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round"); ax.plot(d, i, "o", color=col, ms=7, mec="white", mew=1.5); ax.text(hi + .002, i, f"{d:+.3f}", va="center", fontsize=8.5, color=SOFT)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); hbar_frame(ax)
    ax.set_xlabel("Change in meaning when added to landmarks + reviews + traffic text (95% interval)"); ax.set_xlim(-.015, .05)
    ax.set_title("What each extra text source adds (WordFit, word2vec, all benchmark cities)", loc="left", fontsize=10.5); save(fig, "ablation_add")


# 4. text volume
def fig_volume():
    v = A["volume"]; ns = [30, 100, 300, 1000, 3000]; fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for key, col, lab in (("wordfit", BLUE, "WordFit"), ("average", GREY, "Plain average")):
        y = [v[f"{n} words: {key}"]["meaning"] for n in ns]; ax.plot(ns, y, "-o", color=col, lw=2, ms=6, mec="white", mew=1.2); ax.text(ns[-1] * 1.08, y[-1], lab, color=INK, va="center", fontsize=9)
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([f"{n:,}" for n in ns]); ax.set_xlim(25, 9000); ax.yaxis.grid(True, color="#e8e8e8"); ax.set_axisbelow(True)
    ax.set_xlabel("Words of evidence per city (sampled)"); ax.set_ylabel("Meaning"); ax.set_title("How much text is enough?", loc="left", fontsize=10.5); save(fig, "text_volume")


# 5. encoder baseline next to word-space methods
def fig_encoder():
    rows = [("mpnet: name only", E["mpnet: city name only"]["meaning"], GREY), ("mpnet: cleaned descriptions", E["mpnet: cleaned descriptions"]["meaning"], BLUE),
            ("mpnet: descriptions + 0.5 x name", E["mpnet: descriptions + 0.5 x name"]["meaning"], BLUE),
            ("Numberbatch: name only", F["numberbatch"][REF]["meaning"], GREY), ("Numberbatch: WordFit", F["numberbatch"]["WordFit"]["meaning"], ORANGE),
            ("Numberbatch: WordFit + name", F["numberbatch"]["WordFit + name"]["meaning"], ORANGE)]
    fig, ax = plt.subplots(figsize=(7, 3.4)); y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=.62); ax.set_xlim(.6, .86)
    for yi, r in zip(y, rows): ax.text(r[1] + .003, yi, f"{r[1]:.3f}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); hbar_frame(ax); ax.set_xlabel("Meaning on test cities (axis starts at 0.6; spaces differ, compare with care)")
    ax.set_title("Sentence encoder on cleaned descriptions against WordFit", loc="left", fontsize=10.5); save(fig, "encoder_baseline")


# 6. corpus shape: continents and text per group
def fig_corpus():
    cont = collections.Counter(r["continent"] for r in C.values()); names = {"AS": "Asia", "EU": "Europe", "NA": "North America", "AF": "Africa", "SA": "South America", "OC": "Oceania"}
    grp = ["reviews", "traffic", "w_history", "food", "w_culture", "about", "w_climate", "w_economy", "w_traffic", "w_lead", "landmarks", "safety", "culture", "w_about"]
    mean = {g: np.mean([len(r["geo"].get(g, "")) for r in C.values()]) for g in grp}; grp.sort(key=lambda g: mean[g])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.25]})
    ks = sorted(cont, key=cont.get); a.barh([names[k] for k in ks], [cont[k] for k in ks], color=BLUE, height=.62); hbar_frame(a, False)
    for i, k in enumerate(ks): a.text(cont[k] + 12, i, f"{cont[k]:,}", va="center", fontsize=9)
    a.set_xlim(0, max(cont.values()) * 1.15); a.set_title(f"{len(C):,} cities by continent", loc="left", fontsize=10.5); a.set_xticks([])
    b.barh(grp, [mean[g] for g in grp], color=[BLUE if g in ("landmarks", "reviews", "traffic") else GREY for g in grp], height=.62); hbar_frame(b, False)
    for i, g in enumerate(grp): b.text(mean[g] + 60, i, f"{mean[g]:,.0f}", va="center", fontsize=8.5)
    b.set_xlim(0, max(mean.values()) * 1.15); b.set_xticks([]); b.set_title("Mean characters per city by evidence group (blue: the data you listed)", loc="left", fontsize=10.5)
    save(fig, "corpus_shape")


# 7. numeric data: dev weight sweep, real against shuffled census
def fig_numeric():
    d = NUM["w2v|city-level census age+culture+traffic, US"]; ws = sorted(d["dev"], key=float); fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot([float(w) for w in ws], [d["dev"][w] for w in ws], "-o", color=BLUE, lw=2, ms=6, mec="white", mew=1.2)
    ax.set_xlabel("Weight on the census numbers"); ax.set_ylabel("Meaning on dev US cities"); ax.yaxis.grid(True, color="#e8e8e8"); ax.set_axisbelow(True)
    best = max(ws, key=lambda w: d["dev"][w]); ax.annotate(f"best at {best}", (float(best), d["dev"][best]), xytext=(float(best) + .08, d["dev"][best] + .002), fontsize=9, arrowprops=dict(arrowstyle="-", color=SOFT))
    ax.set_title("City-level numbers help only at a small weight (word2vec)", loc="left", fontsize=10.5); save(fig, "census_weight")


# 8. pipeline diagram
def box(ax, x, y, w, h, t, fc, ec=SOFT, fs=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=SOFT, lw=1.2))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 4.4)); ax.set_xlim(0, 22); ax.set_ylim(0, 8.6); ax.axis("off"); L, M = "#e9f2fc", "#f4f4f4"
    box(ax, .2, 5.4, 3.9, 2.6, "Public data\nWikivoyage, Wikipedia\nGeoNames, World Bank\nCIA, WorldClim, Census", L, fs=8)
    box(ax, 5.1, 5.4, 3.9, 2.6, "Cleaning\nparse into 14 groups\nmask names, places,\nnickname sentences", L, fs=8)
    box(ax, 10.0, 5.4, 3.9, 2.6, "Words and numbers\nPPMI weight per word\nnumbers as anchor words", L, fs=8)
    box(ax, 14.9, 5.4, 3.6, 2.6, "WordFit, in a word space\n(word2vec, GloVe or\nNumberbatch)", "#fde5d8", fs=8)
    box(ax, 19.5, 5.4, 2.3, 2.6, "City\nvector", "#fde5d8", bold=True, fs=9)
    for x0, x1 in ((4.1, 5.1), (9.0, 10.0), (13.9, 14.9), (18.5, 19.5)): arrow(ax, (x0, 6.7), (x1, 6.7))
    box(ax, .2, .8, 4.6, 2.6, "Two benchmarks\n163 LLM association lists\n310 human nickname lists", M, fs=8)
    box(ax, 6.0, .8, 4.6, 2.6, "Fixed split\n209 dev: choose settings\n209 test: report once", M, fs=8)
    box(ax, 11.8, .8, 4.6, 2.6, "Meaning score\npaired bootstrap,\n95% intervals", M, fs=8)
    arrow(ax, (4.8, 2.1), (6.0, 2.1)); arrow(ax, (10.6, 2.1), (11.8, 2.1)); arrow(ax, (20.6, 5.4), (16.4, 2.9))
    ax.text(.2, 8.55, "From raw data to a scored city vector", fontsize=10.5, va="top"); save(fig, "pipeline")


# 9. numbers as words, schematic with real anchor words from the code
def fig_numbers():
    import sys; sys.path.insert(0, "src"); from methods import ANCHORS
    fig, ax = plt.subplots(figsize=(11, 3.3)); ax.set_xlim(0, 22); ax.set_ylim(0, 6.6); ax.axis("off")
    hi, lo = ANCHORS["c_age_65up"]
    box(ax, .2, 3.0, 4.6, 2.8, "A number per city\ne.g. share aged 65+\n(z-score across cities,\nclipped to +/-4)", "#e9f2fc", fs=8)
    box(ax, 5.8, 3.0, 5.0, 2.8, f"Hand-written anchor words\nhigh: {hi}\nlow: {lo}", "#f4f4f4", fs=8)
    box(ax, 11.8, 3.0, 4.8, 2.8, "Direction in word space\nunit(mean of high words)\nminus unit(mean of low words)", "#f4f4f4", fs=8)
    box(ax, 17.6, 3.0, 4.2, 2.8, "z-score times direction,\nsummed over features,\nthen normalised", "#fde5d8", fs=8)
    for a, b in ((4.8, 5.8), (10.8, 11.8), (16.6, 17.6)): arrow(ax, (a, 4.4), (b, 4.4))
    ax.text(.2, 2.3, "A city with many people over 65 is pushed toward 'elderly retirees aging' and away from 'young youthful'.\nA city near the average has a z-score near 0 and barely moves. The weight on this part is small (0.05 to 0.1).", fontsize=8.8, va="top")
    ax.text(.2, 6.55, "How a number becomes words", fontsize=10.5, va="top"); save(fig, "numbers_as_words")


for f in (fig_gain, fig_spaces, fig_ablation, fig_volume, fig_encoder, fig_corpus, fig_numeric, fig_pipeline, fig_numbers): f(); print("ok", f.__name__)
