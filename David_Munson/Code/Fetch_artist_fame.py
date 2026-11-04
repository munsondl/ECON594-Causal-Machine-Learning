"""Collect artist-level fame measures from public sources (no prices).

Run on a computer with internet access, AFTER artist_info_explore.py (it reads the cleaned
artist names from Output/artist_clean.csv). Takes roughly 10-20 minutes; results are cached,
so if it stops you can rerun and it continues where it left off.

For each artist it records:
  - Wikipedia: matched article title, article length, avg monthly pageviews Jan-Sep 2023
    (a window before the data starts, so it can't reflect these sales)
  - Metropolitan Museum of Art: number of objects with this artist in the artist field
  - Art Institute of Chicago: number of artworks whose artist matches this name

Saves to External Data/:
  artist_fame.csv            one row per artist
  artist_fame_cache.json     raw cache (safe to delete to start over)
  sources_artist_fame.csv    variable table for the report
Optional: External Data/wiki_overrides.csv with columns artist_name, wiki_title to fix bad
Wikipedia matches by hand (write "NONE" to force no article). Rerun after editing it.
"""
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "Output"
EXT_DIR = HERE.parent / "External Data"
EXT_DIR.mkdir(exist_ok=True)
CACHE = EXT_DIR / "artist_fame_cache.json"
UA = {"User-Agent": "ECON594-class-project/1.0 (student research; contact via course)"}
PAGEVIEW_START, PAGEVIEW_END = "20230101", "20230930"
# The article's opening paragraph must describe a visual artist ...
ART_WORDS = re.compile(r"ukiyo|woodblock|print|painter|artist|hanga|illustrat|engrav|designer", re.I)
# ... and must not be about manga, anime, games, etc. (these let in wrong matches before)
NOT_ART = re.compile(r"\bmangaka\b|manga (?:artist|series|magazine)|\banime\b|video game|footballer|"
                     r"baseball|politician|\bsinger\b|musician|film director|\bactress\b", re.I)
CACHE_VERSION = "v4"     # bump to ignore old cached matches after changing the matching rule


def norm(s):
    """Lowercase, strip accents (Shikō -> shiko), keep letters/digits."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]+", s.lower())


def title_matches(name, title):
    """Every word of the artist name, including generation numbers like 'III', must appear
    as a whole word in the article title (so 'Hiroshige III' won't match 'Hiroshige',
    'Masao Yoshida' won't match 'Akimi Yoshida', and 'Jo' won't match 'The JoJoLands')."""
    t = set(norm(title))
    return all(w in t for w in norm(name))


def get_json(url, data=None, tries=5):
    for i in range(tries):
        try:
            body = json.dumps(data).encode() if data is not None else None
            headers = dict(UA, **({"Content-Type": "application/json"} if body else {}))
            req = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:                     # network hiccup or 404
            if any(code in str(e) for code in ("403", "404")):   # blocked or not found: don't retry
                return None
            time.sleep((10 if "429" in str(e) else 2) * (i + 1))
    return None


# ---------------------------------------------------------------- sources
def page_info(title):
    """Article title (after redirects), length in bytes, and plain-text opening paragraph."""
    q = urllib.parse.urlencode({"action": "query", "prop": "info|extracts", "exintro": 1,
                                "explaintext": 1, "titles": title, "format": "json", "redirects": 1})
    info = get_json(f"https://en.wikipedia.org/w/api.php?{q}") or {}
    return next(iter(info.get("query", {}).get("pages", {}).values()), {})


def wikipedia(name, override=None):
    if override == "NONE":
        return {"wiki_title": None, "wiki_length": 0, "wiki_pageviews": 0.0}
    page = None
    if override is not None:
        page = page_info(override)
    else:
        q = urllib.parse.urlencode({"action": "query", "list": "search", "format": "json",
                                    "srsearch": f"{name} Japanese artist", "srlimit": 5})
        res = get_json(f"https://en.wikipedia.org/w/api.php?{q}") or {}
        for hit in res.get("query", {}).get("search", []):
            if "disambiguation" in hit["title"].lower() or not title_matches(name, hit["title"]):
                continue
            cand = page_info(hit["title"])             # check the article's opening paragraph
            intro = cand.get("extract", "")
            if ART_WORDS.search(intro) and not NOT_ART.search(intro[:200]):
                page = cand
                break
    if not page or "missing" in page:
        return {"wiki_title": None, "wiki_length": 0, "wiki_pageviews": 0.0}
    title = page["title"]
    t = urllib.parse.quote(title.replace(" ", "_"), safe="")
    pv = get_json("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/"
                  f"all-access/user/{t}/monthly/{PAGEVIEW_START}/{PAGEVIEW_END}") or {}
    views = [it["views"] for it in pv.get("items", [])]
    return {"wiki_title": title, "wiki_length": page.get("length", 0),
            "wiki_pageviews": float(np.mean(views)) if views else 0.0}


def met_count(name):
    q = urllib.parse.urlencode({"artistOrCulture": "true", "q": name})
    res = get_json(f"https://collectionapi.metmuseum.org/public/collection/v1/search?{q}")
    return None if res is None else int(res.get("total") or 0)


def aic_count(name):
    body = {"query": {"match_phrase": {"artist_title": name}}, "limit": 0}
    res = get_json("https://api.artic.edu/api/v1/artworks/search", data=body)
    return None if res is None else int(res.get("pagination", {}).get("total") or 0)


# ---------------------------------------------------------------- run
art = pd.read_csv(OUT_DIR / "artist_clean.csv")
art = art[~art["placeholder"].astype(bool)]
names = sorted(art["artist_name"].dropna().unique())
print(f"Artists to look up: {len(names)}")

overrides = {}
ov_path = EXT_DIR / "wiki_overrides.csv"
if ov_path.exists():
    overrides = dict(pd.read_csv(ov_path).dropna().values)

cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

# Sanity check: a nonsense name should return ~0. If it returns the whole collection,
# that source's search is not filtering and its counts are dropped.
junk = "Zzqxv Nonexistent"
junk_aic, junk_met = aic_count(junk), met_count(junk)
print(f"Sanity check (nonsense name): AIC {junk_aic}, Met {junk_met}  (should be 0 or close)")
USE_MET = junk_met is not None and met_count("Hiroshige") is not None
USE_AIC = junk_aic is not None
if not USE_MET:
    print("Met API is not responding from this computer; skipping Met counts.")
if not USE_AIC:
    print("Art Institute API is not responding from this computer; skipping AIC counts.")

for i, name in enumerate(names, 1):
    key = name + "||" + str(overrides.get(name)) + "||" + CACHE_VERSION
    if key in cache:
        continue
    parts = [p.strip() for p in name.split("/") if p.strip()]     # aliases: "Toyokuni III/Kunisada"
    wiki = max((wikipedia(p, overrides.get(name)) for p in parts), key=lambda d: d["wiki_length"])
    met = [met_count(p) for p in parts] if USE_MET else [None]
    aic = [aic_count(p) for p in parts] if USE_AIC else [None]
    cache[key] = dict(artist_name=name, **wiki,
                      met_count=max([m for m in met if m is not None], default=None),
                      aic_count=max([a for a in aic if a is not None], default=None))
    if i % 10 == 0 or i == len(names):
        CACHE.write_text(json.dumps(cache, indent=1))
        print(f"  {i}/{len(names)} done (last: {name})")
    time.sleep(0.3)                                                # be polite to the APIs
CACHE.write_text(json.dumps(cache, indent=1))

fame = pd.DataFrame([v for k, v in cache.items()
                     if k.split("||")[0] in names and k.endswith("||" + CACHE_VERSION)])
fame = fame.drop_duplicates("artist_name", keep="last")
for col, junk_val in [("aic_count", junk_aic), ("met_count", junk_met)]:
    if junk_val is not None and junk_val > 1000:
        print(f"WARNING: {col} search is not filtering by artist (nonsense name -> {junk_val}); dropping it.")
        fame[col] = np.nan
fame["has_wiki"] = fame["wiki_title"].notna()
for col in ["wiki_length", "wiki_pageviews", "met_count", "aic_count"]:
    fame[f"log_{col}"] = np.log1p(fame[col].astype(float))
fame["date_collected"] = date.today().isoformat()
fame.to_csv(EXT_DIR / "artist_fame.csv", index=False)

today = date.today().isoformat()
src = pd.DataFrame([
    {"variable": "has_wiki / wiki_title", "measures": "Whether the artist has an English Wikipedia article (and which one)",
     "source": "Wikipedia search API, https://en.wikipedia.org/w/api.php", "date_collected": today},
    {"variable": "wiki_length", "measures": "Length of the artist's Wikipedia article in bytes",
     "source": "Wikipedia API (prop=info), https://en.wikipedia.org/w/api.php", "date_collected": today},
    {"variable": "wiki_pageviews", "measures": f"Average monthly pageviews of the article, {PAGEVIEW_START}-{PAGEVIEW_END}",
     "source": "Wikimedia Pageviews API, https://wikimedia.org/api/rest_v1/", "date_collected": today},
    {"variable": "met_count", "measures": "Objects in the Metropolitan Museum of Art collection listing this artist",
     "source": "Met Collection API, https://collectionapi.metmuseum.org/public/collection/v1/search", "date_collected": today},
    {"variable": "aic_count", "measures": "Artworks in the Art Institute of Chicago collection attributed to this artist",
     "source": "Art Institute of Chicago API, https://api.artic.edu/api/v1/artworks/search", "date_collected": today},
])
# Only list sources that actually returned data
for col in ["met_count", "aic_count"]:
    if fame[col].isna().all():
        src = src[src["variable"] != col]
        fame = fame.drop(columns=[col, f"log_{col}"])
        fame.to_csv(EXT_DIR / "artist_fame.csv", index=False)
src.to_csv(EXT_DIR / "sources_artist_fame.csv", index=False)

pd.set_option("display.width", 160)
print("\nSummary:")
num = [c for c in ["wiki_length", "wiki_pageviews", "met_count", "aic_count"] if c in fame]
print(fame[num].describe().round(1).to_string())
print(f"Artists with a Wikipedia match: {fame['has_wiki'].mean():.1%}")
print("\nSpot check (top 10 by Wikipedia pageviews, plus the unseen Munakata):")
show = fame.sort_values("wiki_pageviews", ascending=False).head(10)
show = pd.concat([show, fame[fame["artist_name"].str.contains("Munakata", na=False)]]).drop_duplicates("artist_name")
print(show[["artist_name", "wiki_title"] + num].to_string(index=False))
lots = pd.read_csv(OUT_DIR / "artist_clean.csv").groupby("artist_name").size().rename("lots")
miss = fame[~fame["has_wiki"]].merge(lots, on="artist_name").sort_values("lots", ascending=False).head(15)
print("\nMost frequent artists WITHOUT a Wikipedia match (add them to wiki_overrides.csv if an article exists):")
print(miss[["artist_name", "lots"]].to_string(index=False))
print("\nCheck the wiki_title column in External Data/artist_fame.csv for wrong matches;")
print("fix them in External Data/wiki_overrides.csv and rerun.")
print("Saved External Data/artist_fame.csv and External Data/sources_artist_fame.csv")