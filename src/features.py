"""Raw pages -> one record per city: masked text per evidence group + numeric attributes.

Output data/processed/cities.json. Two masking levels are stored for every text group:
  own : the city's own names are removed (always required, otherwise the name leaks)
  geo : additionally every country, demonym, language, region and other city name is removed,
        so a method can only use what the place is LIKE, not where it IS.
"""
import json, re
import numpy as np, pandas as pd, mwparserfromhell as mw
from collect import geonames, right_place

RAW = "data/raw"
MIN_CHARS = 600           # minimum See+Do evidence for a city to be usable
SECTIONS = {"see": "see", "do": "see", "understand": "about", "get around": "traffic", "get in": "traffic",
            "eat": "food", "drink": "food", "buy": "economy", "work": "economy", "learn": "economy",
            "stay safe": "safety", "stay healthy": "safety", "respect": "culture", "talk": "culture"}
WIKI = {"history": "history", "economy": "economy", "culture": "culture", "demographics": "culture",
        "arts": "culture", "transport": "traffic", "transportation": "traffic", "cuisine": "food", "climate": "climate",
        "geography": "climate", "sports": "culture", "sport": "culture", "religion": "culture",
        "arts and culture": "culture", "media": "culture", "cityscape": "about", "tourism": "about"}


def strip(code):
    t = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|<!--.*?-->", " ", str(code), flags=re.S)
    t = re.sub(r"\[\[(File|Image|Category):[^\[\]]*(\[\[[^\]]*\]\][^\[\]]*)*\]\]", " ", t)
    t = re.sub(r"\{\|.*?\|\}", " ", t, flags=re.S)
    t = mw.parse(t).strip_code(normalize=True, collapse=True)
    return re.sub(r"\s+", " ", re.sub(r"https?://\S+|\bthumb\b|\b\d+px\b", " ", t)).strip()


def sections(text):
    parts = re.split(r"^==([^=].*?)==\s*$", text, flags=re.M)
    yield "", parts[0]
    for h, b in zip(parts[1::2], parts[2::2]): yield h.strip().lower(), b


def parse_voyage(text):
    g = {}
    for h, b in sections(text):
        sec = SECTIONS.get(h, "about" if h == "" else None)
        if not sec: continue
        if sec == "see":
            names, descs = [], []
            for t in mw.parse(b).filter_templates(recursive=False):
                if str(t.name).strip().lower() in ("see", "do", "listing", "marker"):
                    f = {str(p.name).strip(): strip(p.value) for p in t.params}
                    names.append(f.get("name", "")); descs.append(f.get("content", ""))
            links = [strip(l.text or l.title) for l in mw.parse(b).filter_wikilinks()
                     if not re.match(r"(File|Image|Category):", str(l.title))]
            names += links + re.findall(r"'''(.+?)'''", b)
            g.setdefault("landmarks", []).extend(strip(n) for n in names if n)
            g.setdefault("reviews", []).extend([strip(b)] + descs)
        else:
            t = b
            for tpl in re.findall(r"\|\s*content\s*=\s*(.*?)(?=\}\}|\|\s*\w+\s*=)", b, flags=re.S): t += " " + tpl
            g.setdefault(sec, []).append(strip(t))
    return {k: ". ".join(x for x in v if x) for k, v in g.items()}


def parse_wiki(text):
    g = {}
    for h, b in sections(text):
        sec = WIKI.get(h, "lead" if h == "" else None)
        if sec: g.setdefault("w_" + sec, []).append(strip(b)[:8000])
    return {k: " ".join(v) for k, v in g.items()}


class Masker:
    def __init__(self, countries, cities):
        self.geo = set()
        for c in countries.values():
            self.add(c["country"], c["capital"], *re.findall(r"[A-Z][a-z]+", " ".join(c.get("nationality", []))))
            self.add(*re.findall(r"\b[A-Z][a-z]{3,}\b", c.get("fb_languages", "").split("major-language")[0] + " " + c.get("fb_ethnic_groups", "")))
        self.add(*cities, "Europe", "European", "Asia", "Asian", "Africa", "African", "America", "American", "Americas",
                 "Oceania", "Latin America", "UK", "US", "USA", "U.S.", "UAE", "Britain", "British", "England", "English",
                 "Scotland", "Scottish", "Wales", "Welsh", "Holland", "Dutch", "Soviet", "Middle East", "Arab", "Arabic",
                 "Balkan", "Balkans", "Scandinavia", "Scandinavian", "Castilian", "Catalan", "Cantonese", "Mandarin",
                 "Catalonia", "Andalusia", "Bavaria", "Bavarian", "Tuscany", "Lombardy", "Punjab", "Quebec", "Ontario")
        for l in open(f"{RAW}/geonames/admin1.txt", encoding="utf8"):
            self.add(*l.split("\t")[1:3])
        for w in ("Of", "The", "And", "Other", "Most", "Also", "Note", "Official", "Protestant", "Muslim", "Hindu", "Jewish",
                  "Buddhist", "Christian", "Catholic", "Islam", "Orthodox", "Central", "Capital", "Northern", "Southern",
                  "Eastern", "Western", "North", "South", "East", "West", "Centre", "Bath", "Mixed", "White", "Black",
                  "Indigenous", "National", "Major", "Some", "Include", "Includes", "Native", "Pacific", "River", "Islands"):
            self.geo.discard((w.lower(),))

    def add(self, *names):
        for n in names:
            t = tuple(re.findall(r"[^\W\d_]+", n.lower()))
            if t and len("".join(t)) > 2: self.geo.add(t)

    def mask(self, text, own, geo):
        # derived forms leak the name too: Paris -> Parisian, Detroit -> Detroiters
        stems = tuple(o[0] if len(o[0]) <= 5 else o[0][:-1] for o in own if len(o) == 1 and len(o[0]) >= 4)
        toks = re.findall(r"[^\W\d_]+(?:'[a-z]+)?|[^\w\s]|\d+", text)
        low = [re.sub(r"'.*", "", t.lower()) for t in toks]
        out, i = [], 0
        while i < len(toks):
            if stems and toks[i][:1].isupper() and low[i].startswith(stems): i += 1; continue
            for n in (4, 3, 2, 1):
                key = tuple(low[i:i + n])
                if toks[i][:1].isupper() and (key in own or (geo and key in self.geo)):
                    i += n; break
                if n == 1 and geo and (key[0].rstrip("s"),) in self.geo and toks[i][:1].isupper():
                    i += 1; break
            else:
                out.append(toks[i]); i += 1
        return re.sub(r"\s+([.,;:!?)])", r"\1", " ".join(out))


RELIG = {"christian": r"christian|catholic|protestant|orthodox|evangelical|anglican|lutheran", "muslim": r"muslim|islam",
         "hindu": "hindu", "buddhist": "buddhis", "jewish": "jewish|judaism", "unaffiliated": "none|unaffiliated|atheis|no religion"}


def shares(text):
    return [(a.lower(), float(b)) for a, b in re.findall(r"([A-Za-z][^,;%]*?)\s*(?:less than |<|~)?(\d+\.?\d*)%", text)]


def numeric(r, c, clim, acs):
    x = {"log_pop": np.log10(max(r.pop_, 1)), "abs_lat": abs(r.lat), "elevation": r.elev if r.elev > -500 else np.nan,
         "is_capital": float(r.fcode == "PPLC")}
    for k in ("age_0_14", "age_65up", "migrant_pct", "urban_pct", "road_deaths", "internet_pct", "pm25", "gini"):
        x["c_" + k] = c.get(k)
    for k in ("gdp_pc", "tourist_arrivals", "homicide"):
        x["c_log_" + k] = np.log10(c[k] + .1) if c.get(k) is not None else None
    rel = shares(c.get("fb_religions", ""))
    for k, p in RELIG.items(): x["c_rel_" + k] = min(100., max([v for a, v in rel if re.search(p, a)], default=0.)) if rel else None
    eth = np.array([v for _, v in shares(c.get("fb_ethnic_groups", ""))]) / 100
    x["c_ethnic_diversity"] = float(1 - (eth ** 2).sum()) if len(eth) and eth.sum() <= 1.1 else None
    x |= clim or {}
    return {k: (None if v is None or v != v or v == -999 else float(v)) for k, v in x.items()}


def acs_features(e):
    """Real CITY-level age / culture / traffic shares."""
    d = lambda t, i: e[t].get(f"{t}{i:03d}") or 0.
    s = lambda t, ids: sum(d(t, i) for i in ids)
    f = {}
    try:
        p = d("B01001", 1)
        f["age_under18"] = s("B01001", [3, 4, 5, 6, 27, 28, 29, 30]) / p
        f["age_18_24"] = s("B01001", [7, 8, 9, 10, 31, 32, 33, 34]) / p
        f["age_25_34"] = s("B01001", [11, 12, 35, 36]) / p
        f["age_35_64"] = s("B01001", [*range(13, 20), *range(37, 44)]) / p
        f["age_65up"] = s("B01001", [*range(20, 26), *range(44, 50)]) / p
        f["age_median"] = d("B01002", 1)
        n = d("B03002", 1)
        eth = {"white": 3, "black": 4, "native": 5, "asian": 6, "pacific": 7, "multi": 9, "hispanic": 12}
        for k, i in eth.items(): f["cul_" + k] = d("B03002", i) / n
        f["cul_diversity"] = 1 - sum(f["cul_" + k] ** 2 for k in eth)
        f["cul_foreign_born"] = d("B05002", 13) / d("B05002", 1)
        w = d("B08301", 1)
        for k, i in {"car": 2, "transit": 10, "bike": 18, "walk": 19, "wfh": 21}.items(): f["tra_" + k] = d("B08301", i) / w
        mid = [2.5, 7, 12, 17, 22, 27, 32, 37, 42, 52, 74.5, 100]
        f["tra_minutes"] = sum(m * d("B08303", i + 2) for i, m in enumerate(mid)) / d("B08303", 1)
        f["eco_income"] = np.log10(d("B19013", 1)); f["eco_home"] = np.log10(d("B25077", 1))
        f["eco_degree"] = s("B15003", [22, 23, 24, 25]) / d("B15003", 1)
    except (KeyError, ZeroDivisionError): return None
    return f if all(np.isfinite(v) for v in f.values()) else None


def main():
    c, gold = geonames(); c = c.rename(columns={"pop": "pop_"})
    V, W, C, K, A = (json.load(open(f"{RAW}/{f}.json")) for f in ("voyage", "wiki", "country", "climate", "acs"))
    A = {re.sub(r" (city|town|village|CDP|municipality|urban county|metro.*|consolidated.*|\(balance\)|unified.*|and borough).*", "",
                e["name"].split(",")[0]).split("-")[0].split("/")[0]: e
         for e in sorted(A.values(), key=lambda e: e["B01001"]["B01001001"])}
    M = Masker(C, c.city)
    out, why = {}, {}
    for r in c.itertuples():
        v = V.get(r.city)
        if not v: why[r.city] = "no page"; continue
        if not right_place(r, v): why[r.city] = "wrong place"; continue
        txt = parse_voyage(v["text"])
        for d in v.get("districts", []):                  # huge cities keep their landmark listings on sub-pages
            for k, t in parse_voyage(d).items():
                if k in ("landmarks", "reviews", "food"): txt[k] = txt.get(k, "") + ". " + t[:6000]
        if len(txt.get("reviews", "")) < MIN_CHARS: why[r.city] = "thin"; continue
        if W.get(r.city): txt |= parse_wiki(W[r.city]["text"])
        own = {tuple(re.findall(r"[^\W\d_]+", n.lower())) for n in
               [r.city, r.name, r.ascii, v["title"], r.city.replace(" City", "")] + ([W[r.city]["title"].split(",")[0]] if W.get(r.city) else [])}
        own |= {(a.lower(),) for a in r.alt.split(",") if re.fullmatch(r"[^\W\d_]{4,}", a)}        # Wien, Muenchen, Milano
        own |= {(t,) for n in own if len(n) > 1 for t in n if len(t) > 3}
        own |= {(r.city.lower().split("'")[0],)} if "'" in r.city else set()            # tokeniser keeps "Xi'an" whole
        txt = {k: t[:40000] for k, t in txt.items()}
        out[r.city] = dict(country=C[r.cc]["country"], continent=C[r.cc]["continent"], lat=r.lat, lon=r.lon, pop=r.pop_,
                           runner_up=int(r.runner_up), gold=r.city in gold,
                           own={k: M.mask(t, own, False) for k, t in txt.items()},
                           geo={k: M.mask(t, own, True) for k, t in txt.items()},
                           num=numeric(r, C[r.cc], K.get(r.city), None),
                           acs=acs_features(A[r.city]) if r.cc == "US" and r.city in A else None)
    json.dump(out, open("data/processed/cities.json", "w"))
    print(len(out), "cities;", pd.Series(why).value_counts().to_dict())
    print("gold missing:", {g: why.get(g) for g in gold if g not in out})
    print("acs:", sum(bool(o["acs"]) for o in out.values()))
    print(pd.Series([k for o in out.values() for k, t in o["geo"].items() if len(t) > 200]).value_counts().to_string())


if __name__ == "__main__": main()
