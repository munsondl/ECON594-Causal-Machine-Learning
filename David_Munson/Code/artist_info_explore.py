"""Clean and explore the artist_info column (train and test).

Saves the cleaned artist columns to Output/artist_clean.csv for later feature building.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "release"
OUT_DIR = HERE.parent / "Output"
OUT_DIR.mkdir(exist_ok=True)

ERAS = {"edo": (1603, 1868), "meiji": (1868, 1912), "taisho": (1912, 1926), "showa": (1926, 1989)}


# ---------------------------------------------------------------- cleaning
def clean_raw(s):
    """Fix typos in the raw string before parsing."""
    s = s.fillna("").str.strip().str.replace(r"\s+", " ", regex=True)
    # "Kunichika (1835 - 1900" -> add the missing closing parenthesis
    unclosed = s.str.count(r"\(") > s.str.count(r"\)")
    s = s.where(~unclosed, s + ")")
    # "Shinsai (1764? - 1820)" -> drop the "?" after a year (but keep "(1873 - ?)")
    s = s.str.replace(r"(\d{4})\?", r"\1", regex=True)
    return s, unclosed


def year(num, decade_s=None, end=False):
    """'1950' -> 1950; '1950s' -> 1950 (start) or 1959 (end); '?'/missing -> NaN."""
    v = pd.to_numeric(num, errors="coerce")
    if decade_s is not None:
        v = v + np.where(decade_s.eq("s") & end, 9, 0)
    return v


def name_key(name):
    """Order-free key so 'Matsunaga Yasuo' and 'Yasuo Matsunaga' match."""
    return (name.str.lower()
                .str.replace(r"[^\w/ ]", " ", regex=True)
                .str.split()
                .apply(lambda t: " ".join(sorted(t))))


def parse(raw):
    """Split a cleaned artist_info string into name and date pieces."""
    s = raw
    out = pd.DataFrame(index=s.index)
    out["raw"] = s
    out["name"] = s.str.replace(r"\s*\(.*\)\s*$", "", regex=True).str.strip()
    out["after"] = s.str.match(r"(?i)^after\b")                    # copies "after" an artist
    out["alias_name"] = out["name"].str.contains("/")              # one artist, two names: "Toyokuni III/Kunisada"
    out["collab"] = s.str.contains(r"\)\s*and\b", regex=True)      # two artists: "X (dates) and Y (dates)"

    # Life dates: "(1797 - 1858)", "(1873 - ?)", "(born 1945)", "(circa 1764 - 1823)"
    life = s.str.extract(r"(?i)\((?:born\s*|circa\s*)?(\d{4})\s*(?:-\s*(\d{4}|\?))?\)")
    out["birth"] = year(life[0])
    out["death"] = year(life[1])
    died = s.str.extract(r"(?i)\(died\s*(\d{4})\)")[0]               # "(died 1887)"
    out["death"] = out["death"].fillna(year(died))

    # Activity dates: "(active 1874 - 1897)", "(active circa 1950s)", "(active 1920s - 1930s)"
    act = s.str.extract(r"(?i)\(active\s*(?:circa\s*)?(\d{4})(s?)\s*(?:-\s*(\d{4})(s?))?\)")
    out["active_start"] = year(act[0])
    out["active_end"] = year(act[2], act[3].fillna(""), end=True)
    only_decade = out["active_end"].isna() & act[1].eq("s")
    out.loc[only_decade, "active_end"] = out.loc[only_decade, "active_start"] + 9
    # "(active Meiji era)" -> the era's span
    era = s.str.extract(r"(?i)\(active\s+(edo|meiji|taisho|showa)\s+era\)")[0].str.lower()
    era_start = pd.to_numeric(era.map({k: v[0] for k, v in ERAS.items()}), errors="coerce")
    era_end = pd.to_numeric(era.map({k: v[1] for k, v in ERAS.items()}), errors="coerce")
    out["active_start"] = out["active_start"].fillna(era_start)
    out["active_end"] = out["active_end"].fillna(era_end)

    out["born_only"] = s.str.contains(r"(?i)\(born\s*\d{4}\)")     # living / modern artist
    out["dates_unknown"] = s.str.contains(r"(?i)dates unknown")

    # Generic placeholders: "Edo era artist (unsigned)", "Shin-hanga & Modern artist (not read)"
    out["placeholder"] = s.str.contains(r"(?i)unsigned|not read|\bartist\b")
    out["placeholder_group"] = np.where(out["placeholder"], out["name"], "")
    out["key"] = name_key(out["name"])
    return out


def unify(both):
    """One display name and one set of dates per artist, using train+test listings (no prices)."""
    log = {}
    # Display name: most common spelling for each order-free key
    display = both.groupby("key")["name"].agg(lambda x: x.value_counts().index[0])
    n_spell = both.groupby("key")["name"].nunique()
    log["name_order_merges"] = n_spell[n_spell > 1].index.map(
        lambda k: " = ".join(both.loc[both["key"] == k, "name"].unique())).tolist()
    both["name"] = both["key"].map(display)

    # Dates: most common non-missing value per artist overrides inconsistent listings
    conflicts = []
    for col in ["birth", "death", "active_start", "active_end"]:
        mode = both.groupby("key")[col].agg(
            lambda x: x.dropna().value_counts().index[0] if x.notna().any() else np.nan)
        n_vals = both.groupby("key")[col].nunique()
        conflicts += [(display[k], col) for k in n_vals[n_vals > 1].index]
        both[col] = both["key"].map(mode)
    log["date_conflicts"] = conflicts

    # Placeholders keep no dates
    both.loc[both["placeholder"], ["birth", "death", "active_start", "active_end"]] = np.nan
    both["has_dates"] = both[["birth", "death", "active_start"]].notna().any(axis=1)
    # Rough reference year for era comparisons:
    # birth if known, else active start minus 25, else death minus 60
    both["ref_year"] = (both["birth"].fillna(both["active_start"] - 25)
                                     .fillna(both["death"] - 60))
    return both, log


# ---------------------------------------------------------------- run
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
train["y"] = np.log(train["final_bid"])
y_bar = train["y"].mean()

raw_tr, fix_tr = clean_raw(train["artist_info"])
raw_te, fix_te = clean_raw(test["artist_info"])
both = pd.concat([parse(raw_tr).assign(split="train"), parse(raw_te).assign(split="test")],
                 ignore_index=True)
both["original_raw"] = pd.concat([train["artist_info"], test["artist_info"]],
                                 ignore_index=True).fillna("")
both["row_id"] = pd.concat([train["row_id"], test["row_id"]], ignore_index=True)
both, log = unify(both)

tr = both[both["split"] == "train"].reset_index(drop=True)
te = both[both["split"] == "test"].reset_index(drop=True)
tr["y"] = train["y"].to_numpy()

# 0. Cleaning applied
print(f"Train lots: {len(tr):,}   Test lots: {len(te):,}   Overall mean ln(price): {y_bar:.3f}\n")
print("Cleaning applied:")
print(f"  Unclosed parentheses fixed: {fix_tr.sum() + fix_te.sum()} lots")
q = both["original_raw"].str.contains(r"\d{4}\?").sum()
print(f"  '?' after a year removed:   {q} lots")
print(f"  Name-order merges ({len(log['name_order_merges'])}):")
for m in log["name_order_merges"]:
    print(f"    {m}")
print(f"  Artists with inconsistent dates resolved to most common value ({len(log['date_conflicts'])}):")
for nm, col in log["date_conflicts"][:20]:
    vals = both.loc[both["name"] == nm, "original_raw"].value_counts()
    print(f"    {nm:<28} {col:<12} listings: " + "; ".join(f"{r} ({n})" for r, n in vals.head(3).items()))
print()

# 1. Format patterns
print("Format patterns (share of lots, mean y in train):")
for col in ["has_dates", "born_only", "dates_unknown", "placeholder", "after", "alias_name", "collab"]:
    print(f"  {col:<13} train {tr[col].mean():6.1%}   test {te[col].mean():6.1%}   "
          f"mean y {tr.loc[tr[col], 'y'].mean():.3f}")
no_year = tr.loc[tr["ref_year"].isna() & ~tr["placeholder"], "raw"].value_counts()
print(f"\nNon-placeholder entries still without any year: {no_year.sum():,} lots")
print(no_year.head(15).to_string(), "\n")

# 2. Artist-level table
art = tr.groupby("name").agg(train_count=("y", "size"), train_mean_y=("y", "mean"),
                             train_sd_y=("y", "std"), birth=("birth", "first"),
                             death=("death", "first"), ref_year=("ref_year", "first"))
art["test_count"] = te["name"].value_counts().reindex(art.index).fillna(0).astype(int)
art["diff_from_overall"] = art["train_mean_y"] - y_bar
art = art.sort_values("train_count", ascending=False)
art.to_csv(OUT_DIR / "artist_counts.csv")

print(f"Unique artists: train {tr['name'].nunique():,}   test {te['name'].nunique():,}")
print("Train artists by lot count:")
print(pd.cut(art["train_count"], [0, 1, 2, 5, 20, 100, np.inf],
             labels=["1", "2", "3-5", "6-20", "21-100", "100+"]).value_counts(sort=False).to_string())
print("\nTop 25 artists by train count:")
pd.set_option("display.width", 160)
print(art.head(25).round(3).to_string(), "\n")

# 3. Unseen artists in test
unseen = ~te["name"].isin(art.index)
unseen_raw = ~te["original_raw"].isin(tr["original_raw"])
print(f"Test lots with unseen artist, matching on cleaned name: {unseen.sum():,} ({unseen.mean():.1%})")
print(f"Test lots with unseen artist, matching on raw string:   {unseen_raw.sum():,} ({unseen_raw.mean():.1%})")
print(f"  Unseen lots with a usable year: {te.loc[unseen, 'ref_year'].notna().mean():.1%}")
print("  Most common unseen artists:")
print(te.loc[unseen, "raw"].value_counts().head(15).to_string(), "\n")

# 4. Price by era
tr["era_25yr"] = tr["ref_year"] // 25 * 25
print("Mean ln(price) by artist reference year (25-year bins):")
print(tr.groupby("era_25yr")["y"].agg(["size", "mean"]).round(3).to_string())

# Save cleaned columns (no prices) for feature building
keep = ["row_id", "split", "original_raw", "name", "birth", "death", "active_start",
        "active_end", "ref_year", "has_dates", "born_only", "dates_unknown",
        "placeholder", "placeholder_group", "after", "alias_name", "collab"]
both[keep].rename(columns={"name": "artist_name"}).to_csv(OUT_DIR / "artist_clean.csv", index=False)
print("\nSaved Output/artist_counts.csv and Output/artist_clean.csv")
