"""Collect real public data for every candidate city. Each step caches to data/raw and is resumable.

  voyage   Wikivoyage wikitext  -> landmarks, review-like listing text, get-around, eat, safety ...
  wiki     Wikipedia full text  -> history / economy / culture prose
  country  World Bank + CIA Factbook -> age, migration, religion, income ... (COUNTRY level)
  climate  WorldClim 2.1 climate normals
  acs      US Census ACS via censusreporter -> real CITY-level age / culture / commute
"""
import json, os, re, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

UA = {"User-Agent": "city-semantics-research/0.1"}
RAW = "data/raw"


def get(url, tries=5):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception as e:
            if getattr(e, "code", 0) in (400, 404): return None
            err = e
            ra = (getattr(e, "headers", None) or {}).get("retry-after", "")
            time.sleep(max(3 * 2 ** t, int(ra) + 1 if ra.isdigit() else 0))   # honour the server's back-off
    print("FAILED", url[:140], err, flush=True)
    return None


def geonames(min_pop=100_000):
    c = pd.read_csv(f"{RAW}/geonames/cities15000.txt", sep="\t", header=None, quoting=3, keep_default_na=False,
                    usecols=[0, 1, 2, 3, 4, 5, 7, 8, 10, 14, 16],
                    names=["gid", "name", "ascii", "alt", "lat", "lon", "fcode", "cc", "admin1", "pop", "elev"])
    gold = {l.split("|")[0] for l in open("data/gold/associations.txt") if "|" in l}
    alias = {"New York": "New York City", "Krakow": "Kraków", "Marrakech": "Marrakesh", "Bangalore": "Bengaluru",
             "Cancun": "Cancún", "Cologne": "Köln", "Seville": "Sevilla", "Zurich": "Zürich",
             "Frankfurt": "Frankfurt am Main", "Acapulco": "Acapulco de Juárez", "Mecca": "Makkah", "Medina": "Madinah"}
    inv = {v: k for k, v in alias.items()}
    c["city"] = [inv.get(n, inv.get(a, a)) for n, a in zip(c.name, c.ascii)]
    c = c[~c.fcode.isin(["PPLX"])].sort_values("pop", ascending=False)      # PPLX = city districts
    c["runner_up"] = c.groupby("city")["pop"].transform(lambda s: s.iloc[1] if len(s) > 1 else 0)
    c = c.drop_duplicates("city")
    return c[(c["pop"] >= min_pop) | c.city.isin(gold)].reset_index(drop=True), gold


def mw_batch(host, titles, path):
    """Fetch wikitext, 50 titles a request, following redirects."""
    done = json.load(open(path)) if os.path.exists(path) else {}
    todo = [t for t in titles if t not in done]
    for i in range(0, len(todo), 50):
        chunk, cont, failed = todo[i:i + 50], {}, False
        back = {t: t for t in chunk}
        while True:
            q = dict(action="query", prop="revisions", rvprop="content", rvslots="main", redirects=1,
                     format="json", formatversion=2, titles="|".join(chunk), **cont)
            r = get(f"https://{host}/w/api.php?" + urllib.parse.urlencode(q))
            if not r: failed = True; break
            for k in ("normalized", "redirects"):
                for m in r["query"].get(k, []):
                    for a, b in list(back.items()):
                        if b == m["from"]: back[a] = m["to"]
            pages = {p["title"]: p["revisions"][0]["slots"]["main"]["content"]
                     for p in r["query"]["pages"] if p.get("revisions")}
            for a, b in back.items():
                if b in pages: done[a] = {"title": b, "text": pages[b]}
            cont = r.get("continue", {})
            if not cont: break
        if not failed:                       # a failed request must not be recorded as "no such page"
            for t in chunk: done.setdefault(t, None)
        if i % 500 == 0: json.dump(done, open(path, "w")); print(host, i, len(todo), flush=True)
        time.sleep(1.5)
    json.dump(done, open(path, "w"))
    print(host, sum(v is not None for v in done.values()), "pages", flush=True)


def voyage():
    c, _ = geonames()
    mw_batch("en.wikivoyage.org", list(c.city), f"{RAW}/voyage.json")


def km(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2))


def right_place(r, page, tol=60):
    m = page and re.search(r"\{\{\s*geo\s*\|\s*(-?[\d.]+)\s*\|\s*(-?[\d.]+)", page["text"], flags=re.I)
    return bool(m) and km(r.lat, r.lon, float(m[1]), float(m[2])) <= tol


def voyage2():
    """Repair pass: (1) bare names that hit a disambiguation page or a namesake, (2) districts of huge cities."""
    c, _ = geonames(); V = json.load(open(f"{RAW}/voyage.json"))
    adm = dict(l.split("\t")[:2] for l in open(f"{RAW}/geonames/admin1.txt", encoding="utf8"))
    C = json.load(open(f"{RAW}/country.json"))
    bad, cand = [r for r in c.itertuples() if not right_place(r, V.get(r.city))], {}
    for r in bad:
        a, n = adm.get(f"{r.cc}.{r.admin1}", ""), C[r.cc]["country"]
        cand[r.city] = [f"{r.city} City", f"{r.city} ({a})", f"{r.city} ({n})", r.name] + [r.city]
    mw_batch("en.wikivoyage.org", sorted({t for k in cand.values() for t in k}), f"{RAW}/voyage_alt.json")
    alt, n = json.load(open(f"{RAW}/voyage_alt.json")), 0
    for r in bad:
        for t in cand[r.city]:
            if right_place(r, alt.get(t)): V[r.city] = alt[t]; n += 1; break
    print("repaired", n)
    for r in c.itertuples():
        p = V.get(r.city)
        if not p or "districts" in p or not right_place(r, p) or not re.search(re.escape(p["title"]) + "/", p["text"]): continue
        q = dict(action="query", generator="allpages", gapprefix=p["title"] + "/", gaplimit=50, prop="revisions",
                 rvprop="content", rvslots="main", format="json", formatversion=2)
        j = get("https://en.wikivoyage.org/w/api.php?" + urllib.parse.urlencode(q))
        if j is None: continue
        p["districts"] = [x["revisions"][0]["slots"]["main"]["content"] for x in j.get("query", {}).get("pages", []) if x.get("revisions")]
        time.sleep(1)
    json.dump(V, open(f"{RAW}/voyage.json", "w"))
    print("cities with districts", sum(bool(p and p.get("districts")) for p in V.values()))


def wiki():
    """Wikipedia article of each city via Wikidata sitelinks ("New York" the bare title is the state)."""
    V = json.load(open(f"{RAW}/voyage.json")); c, _ = geonames()
    title = {r.city: V[r.city]["title"] for r in c.itertuples() if right_place(r, V.get(r.city))}
    link, ts = {}, sorted(set(title.values()))
    for i in range(0, len(ts), 50):
        r = get("https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode(dict(
            action="wbgetentities", sites="enwikivoyage", titles="|".join(ts[i:i + 50]), props="sitelinks",
            sitefilter="enwiki|enwikivoyage", format="json")))
        for e in (r or {}).get("entities", {}).values():
            s = e.get("sitelinks", {})
            if "enwiki" in s: link[s["enwikivoyage"]["title"]] = s["enwiki"]["title"]
        time.sleep(1)
    print("sitelinks", len(link), "/", len(ts), flush=True)
    mw_batch("en.wikipedia.org", sorted(set(link.values())), f"{RAW}/wiki_pages.json")
    P = json.load(open(f"{RAW}/wiki_pages.json"))
    json.dump({k: P.get(link.get(t)) for k, t in title.items()}, open(f"{RAW}/wiki.json", "w"))


WB = {"age_0_14": "SP.POP.0014.TO.ZS", "age_65up": "SP.POP.65UP.TO.ZS", "migrant_pct": "SM.POP.TOTL.ZS",
      "urban_pct": "SP.URB.TOTL.IN.ZS", "gdp_pc": "NY.GDP.PCAP.PP.CD", "road_deaths": "SH.STA.TRAF.P5",
      "tourist_arrivals": "ST.INT.ARVL", "homicide": "VC.IHR.PSRC.P5", "internet_pct": "IT.NET.USER.ZS",
      "pm25": "EN.ATM.PM25.MC.M3", "gini": "SI.POV.GINI"}


def country():
    rows = [l.rstrip("\n").split("\t") for l in open(f"{RAW}/geonames/countryInfo.txt", encoding="utf8") if l[0] != "#"]
    out = {r[0]: dict(iso3=r[1], fips=r[3], country=r[4], capital=r[5], continent=r[8],
                      languages=r[15], neighbours=r[17]) for r in rows}
    for name, ind in WB.items():
        r = get(f"https://api.worldbank.org/v2/country/all/indicator/{ind}?format=json&mrnev=1&per_page=400")
        for x in (r[1] if r and len(r) > 1 else []):
            if x["country"]["id"] in out: out[x["country"]["id"]][name] = x["value"]
        print(name, sum(name in o for o in out.values()), flush=True)
    tree = get("https://api.github.com/repos/factbook/factbook.json/git/trees/master?recursive=1")
    files = {p["path"].split("/")[1][:2]: p["path"] for p in tree["tree"] if re.fullmatch(r"[a-z\-]+/[a-z]{2}\.json", p["path"])}
    def fb(o):
        p = files.get(o["fips"].lower())
        j = p and get(f"https://raw.githubusercontent.com/factbook/factbook.json/master/{p}")
        ps = (j or {}).get("People and Society", {})
        for k in ("Religions", "Ethnic groups", "Languages", "Median age"):
            o["fb_" + k.lower().replace(" ", "_")] = re.sub("<.*?>", "", json.dumps(ps.get(k, "")))
        o["nationality"] = [x.get("text", "") for x in ps.get("Nationality", {}).values() if isinstance(x, dict)]
    with ThreadPoolExecutor(8) as ex: list(ex.map(fb, out.values()))
    json.dump(out, open(f"{RAW}/country.json", "w"), indent=1)


def climate():
    """WorldClim 2.1 rasters (1970-2000 normals), one download instead of ~2000 throttled API calls."""
    import tifffile
    c, _ = geonames()
    d = f"{RAW}/worldclim/wc2.1_10m_"
    rd = lambda f: tifffile.imread(d + f + ".tif").astype(float)
    yr = lambda v: np.mean([rd(f"{v}_{m:02d}") for m in range(1, 13)], axis=0)
    layers = {"k_temp": rd("bio_1"), "k_temp_max": rd("bio_5"), "k_temp_min": rd("bio_6"), "k_rain": rd("bio_12"),
              "k_rain_season": rd("bio_15"), "k_sun": yr("srad"), "k_wind": yr("wind"), "k_vapour": yr("vapr")}
    out = {}
    for r in c.itertuples():
        i, j = int((90 - r.lat) * 6), int((r.lon + 180) * 6)
        o = {}
        for k, L in layers.items():
            for w in (0, 1, 2):                                   # coastal cells may be sea: widen the window
                box = L[max(0, i - w):i + w + 1, max(0, j - w):j + w + 1]; box = box[(box > -1000) & (box < 60000)]
                if box.size: o[k] = float(box.mean()); break
        out[r.city] = o
    json.dump(out, open(f"{RAW}/climate.json", "w")); print("climate", len(out), sum(len(o) == 8 for o in out.values()))


def acs():
    st = [f"{i:02d}" for i in range(1, 57) if i not in (3, 7, 14, 43, 52)]
    path = f"{RAW}/acs_parts.json"
    parts = json.load(open(path)) if os.path.exists(path) else {}
    for t in "B01001,B01002,B03002,B05002,B08301,B08303,B19013,B25077,B15003".split(","):
        for s in st:
            if f"{t}:{s}" in parts: continue
            r = get(f"https://api.censusreporter.org/1.0/data/show/latest?table_ids={t}&geo_ids=160|04000US{s}", 6)
            if r: parts[f"{t}:{s}"] = {g: [r["geography"][g]["name"], d[t]["estimate"]] for g, d in r["data"].items()}
            time.sleep(1)
        json.dump(parts, open(path, "w")); print(t, sum(k.startswith(t) for k in parts), "/", len(st), flush=True)
    out = {}
    for k, p in parts.items():
        for g, (n, e) in p.items(): out.setdefault(g, {"name": n})[k.split(":")[0]] = e
    out = {g: e for g, e in out.items() if (e.get("B01001", {}).get("B01001001") or 0) > 50_000}
    json.dump(out, open(f"{RAW}/acs.json", "w")); print("acs", len(out))


if __name__ == "__main__":
    for s in sys.argv[1:]: globals()[s]()
