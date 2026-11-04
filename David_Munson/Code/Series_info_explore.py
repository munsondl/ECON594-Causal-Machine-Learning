"""Clean and explore the series_info column (train and test).

Saves the cleaned series columns to Output/series_clean.csv for later feature building.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "release"
OUT_DIR = HERE.parent / "Output"
OUT_DIR.mkdir(exist_ok=True)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 70)

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
train["y"] = np.log(train["final_bid"])
y_bar = train["y"].mean()


# ---------------------------------------------------------------- cleaning
# Sale/promo text the house glued onto the series field (often with no space before it)
PROMOS = {
    "promo_opening_25": r"A?\s*Fuji Arts \$\s*25\s*Opening Special Offer Auction!?\s*(?:Get your bid in!?)?",
    "promo_special_offer": r"A?\s*Fuji Arts Special Offer Auction!?",
    "promo_first_edition": r"(?:Original,\s*)?First Edition (?:printing with 3 color cartouche|Release)",
    "promo_unique_design": r"A unique design, never offered elsewhere!?",
    "ishukankokai": r"Ishu\s*Kankokai Published Commemorative",   # 1920s commemorative publisher
}


def strip_promos(s):
    """Pull promo phrases out of the series text into 0/1 flags."""
    flags = pd.DataFrame(index=s.index)
    for col, pat in PROMOS.items():
        flags[col] = s.str.contains(pat, case=False, regex=True)
        s = s.str.replace(pat, " ", case=False, regex=True)
    return s, flags


def split_glued(s):
    """Fix text the house glued together without spaces.

    - A second 'Series;' later in the field (repeated or extra series) is cut off into `extra`.
    - Words glued mid-title ('of theGenji', 'inGreat Edo') get the missing space back.
    """
    parts = s.str.split(r"(?<=\S)(?=Series\s*[;:])", n=1, regex=True)
    title = parts.str[0].fillna("")
    extra = parts.str[1].fillna("")
    title = title.str.replace(r"(?<=[a-z\)])(?=[A-Z][a-z])", " ", regex=True)
    return title, extra


def clean_series(s):
    """'Series; Signboards for Hit Plays (...)' / 'Series: Hurrah for Japan...' -> series name."""
    raw = s.fillna("").str.strip()
    no_promo, flags = strip_promos(raw)
    title, extra = split_glued(no_promo.str.replace(r"\s+", " ", regex=True).str.strip())
    name = (title.str.replace(r"(?i)^series\s*[;:,.\-]?\s*", "", regex=True)   # drop "Series;" prefix
                 .str.replace(r"\s+", " ", regex=True)
                 .str.strip(" .;:,"))
    flags["untitled_series"] = name.str.contains(r"(?i)^from an untitled series")
    flags["glued_extra"] = extra.str.strip()
    # Year at the end: ", 1917", ", 1845 - 1846", ", circa 1922 - 1926" -> separate column
    yr = name.str.extract(r",\s*(?:circa\s*)?(\d{4})(?:\s*-\s*\d{4})?\s*$")[0]
    flags["series_year"] = pd.to_numeric(yr, errors="coerce")
    name_no_year = name.str.replace(r",\s*(?:circa\s*)?\d{4}(?:\s*-\s*\d{4})?\s*$", "", regex=True)
    flags["series_title_key"] = (name_no_year.str.replace(r"\s*\(.*\)\s*$", "", regex=True)
                                   .str.lower().str.replace(r"[^\w ]", " ", regex=True)
                                   .str.replace(r"\s+", " ", regex=True).str.strip())
    # Order- and punctuation-free key so trivial spelling variants match
    key = (name.str.lower()
               .str.replace(r"[^\w ]", " ", regex=True)
               .str.replace(r"\s+", " ", regex=True)
               .str.strip())
    # Base title without any trailing parenthetical (often a Japanese title or note)
    base_key = (name.str.replace(r"\s*\(.*\)\s*$", "", regex=True).str.lower()
                    .str.replace(r"[^\w ]", " ", regex=True)
                    .str.replace(r"\s+", " ", regex=True).str.strip())
    return raw, name, key, base_key, flags


both = pd.DataFrame({
    "row_id": pd.concat([train["row_id"], test["row_id"]], ignore_index=True),
    "split": ["train"] * len(train) + ["test"] * len(test),
    "series_raw_input": pd.concat([train["series_info"], test["series_info"]], ignore_index=True),
})
both["series_raw"], both["series_name"], both["series_key"], both["series_base_key"], flags = \
    clean_series(both["series_raw_input"])
both = pd.concat([both, flags], axis=1)
both["field_blank"] = both["series_raw"].eq("")                 # nothing at all in the field
both["series_missing"] = both["series_key"].eq("")             # no series title (promo-only counts)
both["has_prefix"] = both["series_raw"].str.match(r"(?i)^series\b")

# Display name: most common spelling for each key
display = (both[~both["series_missing"]].groupby("series_key")["series_name"]
           .agg(lambda x: x.value_counts().index[0]))
both["series"] = both["series_key"].map(display).fillna("")

# Series ID: the title ignoring year and any trailing parenthetical. Series were often made
# across time frames and artists, so the same title is one series regardless of year.
# The year is kept separately in series_year.
both["series_id"] = both["series_title_key"].where(~both["series_missing"], "")

# Artist from the cleaned artist file, if it exists (run artist_info_explore.py first)
art_path = OUT_DIR / "artist_clean.csv"
if art_path.exists():
    art = pd.read_csv(art_path)[["row_id", "split", "artist_name"]]
    both = both.merge(art, on=["row_id", "split"], how="left")
else:
    print("Note: Output/artist_clean.csv not found; artist comparisons skipped.\n")
    both["artist_name"] = np.nan

tr = both[both["split"] == "train"].reset_index(drop=True)
te = both[both["split"] == "test"].reset_index(drop=True)
tr["y"] = train["y"].to_numpy()

# ---------------------------------------------------------------- report
print(f"Train lots: {len(tr):,}   Test lots: {len(te):,}   Overall mean ln(price): {y_bar:.3f}\n")

# 0. Promo text pulled out of the field
promo_cols = list(PROMOS) + ["untitled_series"]
print("Promo / extra text pulled out of series_info (share of lots, mean y in train):")
for col in promo_cols:
    print(f"  {col:<20} train {tr[col].mean():6.1%}   test {te[col].mean():6.1%}   "
          f"n_train {tr[col].sum():>5,}   mean y {tr.loc[tr[col], 'y'].mean():.3f}")
promo_only = both[list(PROMOS)].any(axis=1) & both["series_missing"]
print(f"  Field held only promo text (series now treated as missing): {promo_only.sum():,} lots")
glued = both.loc[both["glued_extra"].ne(""), ["series_name", "glued_extra"]]
print(f"  Second 'Series;' cut off after the title: {len(glued):,} lots. Examples:")
for (t, e), c in glued.value_counts().head(8).items():
    print(f"    [{t}]  +  [{e[:60]}]  ({c})")
spaced = both["series_raw"].str.contains(r"[a-z\)][A-Z][a-z]") & ~both["series_missing"]
print(f"  Missing spaces restored inside titles: {spaced.sum():,} lots. Examples:")
for t, c in both.loc[spaced, "series_name"].value_counts().head(8).items():
    print(f"    {t}  ({c})")
print()

# 1. Format and missingness
print("Format:")
print(f"  Field blank           train {tr['field_blank'].mean():6.1%}   test {te['field_blank'].mean():6.1%}")
print(f"  No series title       train {tr['series_missing'].mean():6.1%}   test {te['series_missing'].mean():6.1%}")
print(f"  Starts with 'Series'  {both.loc[~both['series_missing'], 'has_prefix'].mean():.1%} of non-missing")
odd = both.loc[~both["series_missing"] & ~both["has_prefix"], "series_raw"].value_counts()
if len(odd):
    print("  Non-missing entries without the 'Series' prefix:")
    print(odd.head(10).to_string())
seps = both["series_raw"].str.extract(r"(?i)^series\s*([;:,.\-]?)")[0].value_counts(dropna=True)
print("  Separator after 'Series':", dict(seps))
print()

print("Mean ln(price): missing vs. has series")
print(tr.groupby("series_missing")["y"].agg(["size", "mean", "std"]).round(3).to_string(), "\n")

# Is missingness just an artist effect? Compare within artist.
if tr["artist_name"].notna().any():
    g = tr.groupby(["artist_name", "series_missing"])["y"].mean().unstack()
    n = tr.groupby(["artist_name", "series_missing"]).size().unstack().fillna(0)
    ok = (n[False] >= 10) & (n[True] >= 10)
    gap = (g.loc[ok, True] - g.loc[ok, False])
    print(f"Within-artist gap (missing minus has series), artists with 10+ lots of each: {ok.sum()}")
    print(f"  mean gap {gap.mean():.3f}   median {gap.median():.3f}   (positive = missing sells higher)")
    print(gap.sort_values().round(3).to_frame("gap").join(n.loc[ok].astype(int)).head(10).to_string(), "\n")

# 2. Spelling variants merged by the cleaning
n_spell = both[~both["series_missing"]].groupby("series_key")["series_raw"].nunique()
print(f"Series keys written more than one way: {(n_spell > 1).sum()}")
for k in n_spell[n_spell > 1].index[:10]:
    forms = both.loc[both["series_key"] == k, "series_raw"].value_counts()
    print("    " + "  |  ".join(f"{f} ({c})" for f, c in forms.head(3).items()))
# Possible further variants: same base title, different parenthetical
nb = both[~both["series_missing"]].groupby("series_base_key")["series_key"].nunique()
print(f"\nBase titles with more than one full title (check by eye): {(nb > 1).sum()}")
for b in nb[nb > 1].index[:10]:
    forms = both.loc[both["series_base_key"] == b, "series"].value_counts()
    print("    " + "  |  ".join(f"{f} ({c})" for f, c in forms.head(3).items()))
print()

# 3. Series-level table
has = tr[~tr["series_missing"]]
ser = has.groupby("series").agg(train_count=("y", "size"), train_mean_y=("y", "mean"),
                                train_sd_y=("y", "std"),
                                n_artists=("artist_name", "nunique"),
                                main_artist=("artist_name", lambda x: x.value_counts().index[0]
                                             if x.notna().any() else ""))
ser["test_count"] = te.loc[~te["series_missing"], "series"].value_counts().reindex(ser.index).fillna(0).astype(int)
ser["diff_from_overall"] = ser["train_mean_y"] - y_bar
ser = ser.sort_values("train_count", ascending=False)
ser.to_csv(OUT_DIR / "series_counts.csv")

print(f"Unique series: train {has['series'].nunique():,}   test {te.loc[~te['series_missing'], 'series'].nunique():,}")
print("Train series by lot count:")
print(pd.cut(ser["train_count"], [0, 1, 2, 5, 20, 100, np.inf],
             labels=["1", "2", "3-5", "6-20", "21-100", "100+"]).value_counts(sort=False).to_string())
print(f"Series with more than one artist: {(ser['n_artists'] > 1).sum()}")
print("\nTop 25 series by train count:")
print(ser.head(25).round(3).to_string(), "\n")

# 4. Unseen series in test
te_has = te[~te["series_missing"]]
unseen = ~te_has["series"].isin(ser.index)
print(f"Test lots with a series unseen in train: {unseen.sum():,} "
      f"({unseen.mean():.1%} of test lots with a series, {unseen.sum() / len(te):.1%} of all test)")
print(te_has.loc[unseen, "series"].value_counts().head(10).to_string())
# Looser match on series_id: title without year/parenthetical
seen_ids = set(has["series_id"])
unseen_id = ~te_has["series_id"].isin(seen_ids)
print(f"Matching on series ID: {unseen_id.sum():,} unseen ({unseen_id.sum() / len(te):.1%} of all test)")
rescued = te_has.loc[unseen & ~unseen_id, "series"].value_counts()
if len(rescued):
    print("  Rescued by the series-ID match (test series -> train series with same ID):")
    for s_, c in rescued.head(10).items():
        sid = te_has.loc[te_has["series"] == s_, "series_id"].iloc[0]
        tr_forms = has.loc[has["series_id"] == sid, "series"].value_counts().head(2)
        no_yr = " [test listing has no year]" if te_has.loc[te_has["series"] == s_, "series_year"].isna().all() else ""
        print(f"    {s_} ({c})  ->  " + "; ".join(f"{f} ({n})" for f, n in tr_forms.items()) + no_yr)
print()

# 5. How much does series add beyond artist? (in-sample, groups with 5+ lots, exploration only)
def r2_of_groups(df, cols, min_n=5):
    grp = df.groupby(cols)["y"]
    m, c = grp.transform("mean"), grp.transform("size")
    pred = np.where(c >= min_n, m, df["y"].mean())
    return 1 - ((df["y"] - pred) ** 2).sum() / ((df["y"] - df["y"].mean()) ** 2).sum()

if tr["artist_name"].notna().any():
    t2 = tr.assign(series_or_none=tr["series"].replace("", "(none)"))
    print("Share of variance explained by group means (in-sample, rough guide only):")
    print(f"  artist alone:        {r2_of_groups(t2, ['artist_name']):.3f}")
    print(f"  series alone:        {r2_of_groups(t2, ['series_or_none']):.3f}")
    print(f"  artist x series:     {r2_of_groups(t2, ['artist_name', 'series_or_none']):.3f}")

# Save cleaned columns (no prices)
keep = (["row_id", "split", "series_raw", "series", "series_id", "series_title_key", "series_year",
         "series_missing", "field_blank", "glued_extra"] + promo_cols)
both[keep].to_csv(OUT_DIR / "series_clean.csv", index=False)
print("\nSaved Output/series_counts.csv and Output/series_clean.csv")