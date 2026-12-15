"""Second meaning benchmark, written by humans: city nicknames from Wikipedia lists + Wikidata P1449.
"Motor City" -> detroit: motor.  Output data/gold/nicknames.json {city: [words]}."""
import json, os, re, urllib.parse
from collections import defaultdict
import numpy as np
from collect import get
from features import strip, Masker, geonames

STATES = """Alabama,Alaska,Arizona,Arkansas,California,Colorado,Connecticut,Delaware,Florida,Georgia (U.S. state),Hawaii,Idaho,
Illinois,Indiana,Iowa,Kansas,Kentucky,Louisiana,Maine,Maryland,Massachusetts,Michigan,Minnesota,Mississippi,Missouri,Montana,
Nebraska,Nevada,New Hampshire,New Jersey,New Mexico,New York State,North Carolina,North Dakota,Ohio,Oklahoma,Oregon,
Pennsylvania,Rhode Island,South Carolina,South Dakota,Tennessee,Texas,Utah,Vermont,Virginia,Washington,West Virginia,
Wisconsin,Wyoming""".replace("\n", "").split(",")
PAGES = [f"List of city nicknames in {s}" for s in STATES] + [
    "List of city and town nicknames in India", "List of city nicknames and slogans in Canada",
    "List of city and town nicknames in the United Kingdom", "List of city nicknames in Pakistan",
    "List of city and municipality nicknames in the Philippines", "List of city nicknames in Australia"]
STOP = set("""the of a an and in to for is it on at by with from its city cities town capital world america american state where
you your our we us that this be as s t big little great new old best most first home place south north east west southern
northern eastern western central own nickname known called slogan also official gateway metro center centre county u.s usa
united states nation all are not can up out if one two no will so or their his her he she they has have was were nation's
world's country's state's america's birthplace there more than what who when day ever now very only largest biggest""".split())


def pages():
    out = {}
    for i in range(0, len(PAGES), 20):
        r = get("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(dict(
            action="query", prop="revisions", rvprop="content", rvslots="main", redirects=1, format="json",
            formatversion=2, titles="|".join(PAGES[i:i + 20]))))
        for p in r["query"]["pages"]:
            if p.get("revisions"): out[p["title"]] = p["revisions"][0]["slots"]["main"]["content"]
    return out


def entries(t):
    """Yield (city, nickname) from bullet lists (US / UK / Canada) and from wikitables (India)."""
    t = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|\{\{Efn.*?\}\}", "", t, flags=re.S | re.I)
    cur = None
    for line in t.split("\n"):
        cell = re.match(r"^\|\s*'*\[\[([^\]]+)\]\]'*\s*$", line)
        if cell: cur = strip(f"[[{cell[1]}]]"); continue
        m = re.match(r"^(\*+)\s*(.*)", line)
        if not m: continue
        s = strip(m[2]).strip(" '")
        parts = re.split(r"\s+[–—-]\s+|:\s+", s, maxsplit=1)
        linked = bool(re.match(r"^'*\[\[", m[2].strip()))
        if len(m[1]) == 1 and (linked or len(parts) == 2):
            cur = re.sub(r",.*", "", parts[0]).strip(" '\"")
            if len(parts) == 2: yield cur, parts[1]
        elif cur:                                                    # quoted part is the nickname, rest is explanation
            q = re.match(r'^["“](.+?)["”]', s)
            yield cur, (q[1] if q else parts[0])


def main():
    c, _ = geonames()
    adm = dict(l.split("\t")[:2] for l in open("data/raw/geonames/admin1.txt", encoding="utf8"))
    by_gid = {str(r.gid): r.city for r in c.itertuples()}
    region = {r.city: (r.cc, adm.get(f"{r.cc}.{r.admin1}", "")) for r in c.itertuples()}
    cc = {"India": "IN", "Canada": "CA", "United Kingdom": "GB", "Pakistan": "PK", "Philippines": "PH", "Australia": "AU"}
    nick = defaultdict(set)
    for title, t in pages().items():
        where = re.sub(r"^.*? in (the )?", "", title)
        state = where.replace(" (U.S. state)", "").replace(" State", "")
        for city, n in entries(t):
            city = {"New York City": "New York"}.get(city, city)
            r = region.get(city)                                     # same name is not enough: Paris, Texas
            if r and ((where in cc and r[0] == cc[where]) or (where not in cc and r == ("US", state))): nick[city].add(n)
    q = ('SELECT ?g ?n WHERE { ?city wdt:P1449 ?n; wdt:P1566 ?g; wdt:P1082 ?p. FILTER(?p>50000 && LANG(?n)="en") }')
    if not os.path.exists("data/raw/wd_nick.json"):
        r = get("https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(q))
        json.dump(r["results"]["bindings"], open("data/raw/wd_nick.json", "w"))
    for b in json.load(open("data/raw/wd_nick.json")):
        if b["g"]["value"] in by_gid: nick[by_gid[b["g"]["value"]]].add(b["n"]["value"])
    C = json.load(open("data/raw/country.json")); M = Masker(C, c.city)
    vocab = set(np.load("data/processed/w2v.npz")["words"][:].tolist())
    out = {}
    for city in c.city:
        if city not in nick: continue
        own = {(w,) for w in re.findall(r"[a-z]+", city.lower())} | {tuple(city.lower().split())}
        ws = []
        for n in sorted(nick[city]):
            n = re.split(r"[(\[]|[.;] ", n)[0]
            if len(n) > 60: continue                      # explanations, not nicknames
            for w in re.findall(r"[a-z]{3,}", re.sub(r"'s\b", "", M.mask(n, own, True)).lower()):
                if w not in STOP and w in vocab and w not in ws: ws.append(w)
        if ws: out[city] = sorted(ws)
    json.dump(out, open("data/gold/nicknames.json", "w"), indent=0, sort_keys=True)
    print(len(out), "cities", sum(map(len, out.values())), "words")
    for k in ("Detroit", "Paris", "Las Vegas", "Jaipur", "Pittsburgh", "Manchester", "Toronto", "Boston", "Calgary", "Bradford", "Chicago"): print(k, out.get(k))


main()
