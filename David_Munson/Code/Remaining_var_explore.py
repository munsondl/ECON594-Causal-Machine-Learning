"""Explore the last three columns: pulled_at, original, final_bid.

Saves parsed time columns to Output/time_clean.csv for later feature building.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "release"
OUT_DIR = HERE.parent / "Output"
OUT_DIR.mkdir(exist_ok=True)
pd.set_option("display.width", 160)

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
train["y"] = np.log(train["final_bid"])
y_bar = train["y"].mean()

both = pd.concat([train.assign(split="train"), test.assign(split="test")], ignore_index=True)
both["pulled_at"] = pd.to_datetime(both["pulled_at"], errors="coerce")

# Optional context from earlier scripts (no prices)
for f, cols in [("artist_clean.csv", ["artist_name"]),
                ("condition_clean.csv", ["template_this_print"]),
                ("series_clean.csv", ["promo_opening_25", "promo_special_offer"])]:
    p = OUT_DIR / f
    if p.exists():
        both = both.merge(pd.read_csv(p)[["row_id", "split"] + cols], on=["row_id", "split"], how="left")
both["clearance"] = both["link_text"].fillna("").str.lower().str.contains("clearance")

tr = both[both["split"] == "train"].copy()
te = both[both["split"] == "test"].copy()
if "artist_name" in tr:
    tr["resid"] = tr["y"] - tr.groupby("artist_name")["y"].transform("mean")
else:
    tr["resid"] = np.nan

print(f"Train lots: {len(tr):,}   Test lots: {len(te):,}   Overall mean ln(price): {y_bar:.3f}\n")

# ---------------------------------------------------------------- final_bid
print("=== final_bid (train only) ===")
fb = tr["final_bid"]
print(fb.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(2).to_string())
print(f"Whole-dollar bids: {(fb % 1 == 0).mean():.1%}")
print("Most common exact prices:")
print(fb.value_counts().head(12).to_string())
print("Share at or below common floors:  "
      + "   ".join(f"<=${v}: {(fb <= v).mean():.1%}" for v in [10, 20, 25, 30, 50]))
print(f"ln(price) skew: {tr['y'].skew():.3f}\n")

# ---------------------------------------------------------------- original
print("=== original ===")
print(f"Missing: train {tr['original'].isna().mean():.1%}   test {te['original'].isna().mean():.1%}")
print(f"Share original=1: train {tr['original'].mean():.1%}   test {te['original'].mean():.1%}")
o = tr.groupby("original").agg(n=("y", "size"), mean_y=("y", "mean"), resid=("resid", "mean"))
print(o.round(3).to_string())
print("Original x clearance title (mean y, n):")
print(tr.pivot_table(index="original", columns="clearance", values="y",
                     aggfunc=["mean", "size"]).round(3).to_string(), "\n")

# ---------------------------------------------------------------- pulled_at
print("=== pulled_at ===")
print(f"Unparsed timestamps: train {tr['pulled_at'].isna().sum()}   test {te['pulled_at'].isna().sum()}")
for name, d in [("train", tr), ("test", te)]:
    print(f"  {name:<5} range {d['pulled_at'].min()}  to  {d['pulled_at'].max()}   "
          f"distinct timestamps {d['pulled_at'].nunique():,}")

# Pulls (each distinct timestamp = one capture batch)
pulls = (both.groupby("pulled_at")
             .agg(train_n=("split", lambda s: (s == "train").sum()),
                  test_n=("split", lambda s: (s == "test").sum())))
pulls["test_share"] = pulls["test_n"] / (pulls["train_n"] + pulls["test_n"])
ty = tr.groupby("pulled_at").agg(mean_y=("y", "mean"), resid=("resid", "mean"),
                                 clearance=("clearance", "mean"))
if "template_this_print" in tr:
    ty["this_print_tmpl"] = tr.groupby("pulled_at")["template_this_print"].mean()
pulls = pulls.join(ty)
pulls.to_csv(OUT_DIR / "pulls.csv")
print(f"\nDistinct pulls: {len(pulls):,}.  Pulls with only train: {(pulls['test_n'] == 0).sum()}, "
      f"only test: {(pulls['train_n'] == 0).sum()}, both: {((pulls['train_n'] > 0) & (pulls['test_n'] > 0)).sum()}")
print(f"Overall test share: {len(te) / len(both):.1%}.  Spread of test share across pulls with 50+ lots: "
      f"{pulls.loc[pulls['train_n'] + pulls['test_n'] >= 50, 'test_share'].describe()[['min', 'mean', 'max']].round(3).to_dict()}")
print("\nLargest 20 pulls:")
print(pulls.assign(total=pulls["train_n"] + pulls["test_n"]).sort_values("total", ascending=False)
      .head(20).round(3).to_string(), "\n")

# By month
both["month"] = both["pulled_at"].dt.to_period("M")
tr["month"] = tr["pulled_at"].dt.to_period("M")
te["month"] = te["pulled_at"].dt.to_period("M")
m = pd.DataFrame({"train_n": tr["month"].value_counts(), "test_n": te["month"].value_counts()}).fillna(0).astype(int)
m["test_share"] = (m["test_n"] / (m["train_n"] + m["test_n"])).round(3)
m = m.join(tr.groupby("month").agg(mean_y=("y", "mean"), resid=("resid", "mean"),
                                   clearance=("clearance", "mean")).round(3))
if "template_this_print" in tr:
    m["this_print_tmpl_train"] = tr.groupby("month")["template_this_print"].mean().round(3)
    m["this_print_tmpl_test"] = te.groupby("month")["template_this_print"].mean().round(3)
print("By month (resid = mean net of artist):")
print(m.sort_index().to_string(), "\n")

# Day of week / hour of capture
print("Day of week of capture (train):")
print(tr.groupby(tr["pulled_at"].dt.day_name())["y"].agg(["size", "mean"]).round(3).to_string())
print("\nHour of capture (train):")
print(tr.groupby(tr["pulled_at"].dt.hour)["y"].agg(["size", "mean"]).round(3).to_string(), "\n")

# Is the split random with respect to time? Compare the test-share trend.
corr = np.corrcoef(both["pulled_at"].astype("int64"), (both["split"] == "test").astype(int))[0, 1]
print(f"Correlation between capture time and being in test: {corr:.3f} "
      f"(near 0 = test drawn at random across time)")

# Save parsed time columns (no prices)
out = both[["row_id", "split", "pulled_at"]].copy()
out["pull_id"] = out["pulled_at"].rank(method="dense").astype("Int64")
out["days_since_first"] = (out["pulled_at"] - out["pulled_at"].min()).dt.total_seconds() / 86400
out["month"] = out["pulled_at"].dt.to_period("M").astype(str)
out["dow"] = out["pulled_at"].dt.dayofweek
out["hour"] = out["pulled_at"].dt.hour
out["pull_size"] = out.groupby("pulled_at")["row_id"].transform("size")
out.to_csv(OUT_DIR / "time_clean.csv", index=False)
print("\nSaved Output/pulls.csv and Output/time_clean.csv")