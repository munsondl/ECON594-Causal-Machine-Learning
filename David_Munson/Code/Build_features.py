"""Merge the cleaned columns and the external artist data into one feature table.

Run after the explore scripts (they write Output/*_clean.csv) and fetch_artist_fame.py.
Saves Output/features.csv: one row per lot (train and test), no prices except y for train.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "release"
OUT_DIR = HERE.parent / "Output"
EXT_DIR = HERE.parent / "External Data"

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
both = pd.concat([train.assign(split="train"), test.assign(split="test")], ignore_index=True)
both["y"] = np.log(both["final_bid"])                      # NaN for test
KEY = ["row_id", "split"]


def load(name):
    p = OUT_DIR / name
    if not p.exists():
        raise SystemExit(f"Missing Output/{name}. Run the explore scripts first.")
    return pd.read_csv(p)


# ---------------------------------------------------------------- cleaned columns
art = load("artist_clean.csv")
ART = ["ref_year", "birth", "death", "active_start", "active_end", "has_dates", "born_only",
       "dates_unknown", "placeholder", "after", "alias_name", "collab"]
both = both.merge(art[KEY + ["artist_name"] + ART], on=KEY, how="left", validate="one_to_one")

ser = load("series_clean.csv")
SER = ["series_missing", "field_blank", "series_year", "promo_opening_25", "promo_special_offer",
       "promo_first_edition", "promo_unique_design", "ishukankokai", "untitled_series"]
SER = [c for c in SER if c in ser]
both = both.merge(ser[KEY + ["series_id"] + SER], on=KEY, how="left", validate="one_to_one")
both["series_id"] = both["series_id"].fillna("").replace("", "__none__")

cond = load("condition_clean.csv")
COND = [c for c in cond.columns
        if c not in KEY + ["body", "grade", "color_grade", "detail_grade"]]
both = both.merge(cond[KEY + COND], on=KEY, how="left", validate="one_to_one")

# ---------------------------------------------------------------- external: artist fame
FAME = []
fame_path = EXT_DIR / "artist_fame.csv"
if fame_path.exists():
    fame = pd.read_csv(fame_path).drop_duplicates("artist_name")
    FAME = [c for c in ["has_wiki", "log_wiki_length", "log_wiki_pageviews", "log_aic_count"] if c in fame]
    both = both.merge(fame[["artist_name"] + FAME], on="artist_name", how="left")
    both[FAME] = both[FAME].fillna(0)          # placeholders / no article -> 0
else:
    print("Note: External Data/artist_fame.csv not found; building without fame features.")

# ---------------------------------------------------------------- link_text features
lt = both["link_text"].fillna("").str.lower()
LT = {
    "lt_clearance_drastic": r"drastic price reduction",
    "lt_clearance_opportunity": r"clearance opportunity",
    "lt_reprint_clearance": r"fine old reprint clearance",
    "lt_clearance_any": r"clearance",
    "lt_overstock": r"overstock",
    "lt_bargain": r"bargain",
    "lt_group_1891": r"group, 1891",
    "lt_single_oban": r"single oban",
    "lt_diptych": r"diptych",
    "lt_triptych": r"triptych",
    "lt_polyptych": r"pentaptych|hexaptych|polyptych",
    "lt_kuchie": r"kuchi-?e",
    "lt_47_ronin": r"47 ronin",
    "lt_chapter": r"chapter \d+",
    "lt_scene_from": r"scene from",
    "lt_numbered": r"^no\. ?\d+",
}
for col, pat in LT.items():
    both[col] = lt.str.contains(pat, regex=True)
years = lt.str.findall(r"\b(1[6-9]\d\d|20[0-2]\d)\b")
both["lt_year"] = pd.to_numeric(years.str[-1], errors="coerce")
both["lt_n_words"] = lt.str.split().str.len()
both["title_key"] = lt.str.replace(r"\s+", " ", regex=True).str.strip()

# How often each artist / series / exact title is listed (train + test listings, no prices)
both["artist_freq"] = both.groupby("artist_name")["row_id"].transform("size")
both["series_freq"] = np.where(both["series_id"] == "__none__", 0,
                               both.groupby("series_id")["row_id"].transform("size"))
both["title_freq"] = both.groupby("title_key")["row_id"].transform("size")

# ---------------------------------------------------------------- save
NUM = (["original"] + ART + SER + COND + FAME + list(LT) +
       ["lt_year", "lt_n_words", "artist_freq", "series_freq", "title_freq"])
for c in NUM:
    if both[c].dtype == object:
        both[c] = both[c].replace({"True": 1, "False": 0})
    both[c] = pd.to_numeric(both[c], errors="coerce").astype(float)

out = both[KEY + ["y", "pulled_at", "link_text", "artist_info", "series_info", "condition",
                  "artist_name", "series_id", "title_key"] + NUM]
out.to_csv(OUT_DIR / "features.csv", index=False)
print(f"Saved Output/features.csv: {len(out):,} rows "
      f"({(out['split'] == 'train').sum():,} train, {(out['split'] == 'test').sum():,} test), "
      f"{len(NUM)} numeric features + 3 high-cardinality keys + text")