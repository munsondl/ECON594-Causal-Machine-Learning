"""Clean and explore the condition column (train and test).

Saves parsed condition flags to Output/condition_clean.csv for later feature building.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "release"
OUT_DIR = HERE.parent / "Output"
OUT_DIR.mkdir(exist_ok=True)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 90)

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
train["y"] = np.log(train["final_bid"])
y_bar = train["y"].mean()

both = pd.DataFrame({
    "row_id": pd.concat([train["row_id"], test["row_id"]], ignore_index=True),
    "split": ["train"] * len(train) + ["test"] * len(test),
    "condition_raw": pd.concat([train["condition"], test["condition"]], ignore_index=True)
                       .fillna("").str.strip(),
})
c = (both["condition_raw"].str.lower().str.replace(r"\s+", " ", regex=True)
     .str.replace(r"\bexell?ent\b", "excellent", regex=True))          # "Exellent" typo

# ---------------------------------------------------------------- parsing
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}

# Opening sentence comes in two templates:
#   "This print with nice color and detail as shown."   and   "Nice color and detail."
# plus "Excellent overall with no issues to report." and "A beautiful clean print with ..."
first = c.str.split(r"\.", n=1, regex=True).str[0].str.strip()
both["first_sentence"] = first
both["template_this_print"] = first.str.startswith("this print with")
both["template_beautiful"] = first.str.contains(r"beautiful clean print")
both["no_issues"] = c.str.contains(r"no issue[sd]? to report|no flaws to note|pristine condition")

GRADES = r"(excellent|very good|good|nice|fine|fair)"
color_g = first.str.extract(GRADES + r"\s+colou?r")[0]
detail_g = first.str.extract(GRADES + r"\s+detail")[0]
detail_g = detail_g.fillna(color_g.where(first.str.contains(r"colou?r and detail")))  # "nice color and detail"
GRADE_NUM = {"fair": 0, "good": 1, "fine": 2, "nice": 2, "very good": 2, "excellent": 3}
both["color_grade"] = color_g.fillna("none")
both["detail_grade"] = detail_g.fillna("none")
clean_print = first.str.extract(r"(?:a )?(nice|beautiful) clean print")[0].map({"nice": "nice", "beautiful": "excellent"})
both["grade"] = (color_g.fillna(detail_g).where(~both["no_issues"], "excellent")
                 .fillna(clean_print).fillna("none"))
both["grade_num"] = both["grade"].map(GRADE_NUM).astype(float)
both["color_grade_num"] = color_g.map(GRADE_NUM).astype(float)
both["detail_grade_num"] = detail_g.map(GRADE_NUM).astype(float)
both["color_mentioned"] = first.str.contains(r"colou?r")       # praised color, not just detail
both["excellent_condition_overall"] = c.str.contains(r"excellent condition overall")
both["missing"] = c.eq("")

# Format: multi-panel or multi-print sets
panels = c.str.extract(r"\b(one|two|three|four|five|six|seven|eight) (?:separate |attached )?panels?\b")[0]
both["n_panels"] = panels.map(NUM).fillna(1)
both["panels_separate"] = c.str.contains(r"separate panels")
both["panels_attached"] = c.str.contains(r"attached panels")
both["multi_print_set"] = c.str.contains(r"some prints|one print has|each print|the prints")

# Defects (lots mentioning each)
DEFECTS = {
    "backed": r"backed|backing|mounted",
    "trimmed": r"trimm",
    "crease": r"creas",
    "fold": r"\bfold|centerfold",
    "wrinkle": r"wrinkl",
    "repair": r"repair",
    "hole": r"\bholes?\b|wormhole|worm hole",
    "tear": r"\btears?\b|\btorn\b",
    "loss": r"\bloss|\blosses\b",
    "thinning": r"thin",
    "separation": r"separation",
    "stain": r"stain",
    "spot": r"\bspot",
    "toning": r"\bton(?:ed|ing)\b|brown",
    "fading": r"fad(?:ed|ing|e)\b",
    "rubbing": r"rubb",
    "soiling": r"soil|dirt",
    "tape": r"\btape",
    "foxing": r"fox",
    "pinhole": r"pinhole|pin hole",
    "stitching": r"stitch",                       # album prints: stitching holes at side
    "backing_line": r"line where backing",        # line where backing papers meet
}
for name, pat in DEFECTS.items():
    both[f"d_{name}"] = c.str.contains(pat, regex=True)
defect_cols = [f"d_{k}" for k in DEFECTS]
both["n_defect_types"] = both[defect_cols].sum(axis=1)

# Severity words
both["throughout"] = c.str.contains(r"throughout|overall (?:toning|creasing|wrinkling)")
both["mild_words"] = c.str.count(r"\b(?:slight|slightly|light|lightly|faint|small|tiny|minor|a few|a couple)\b")
both["shipped_rolled"] = c.str.contains(r"shipped rolled")
both["shipped_folded"] = c.str.contains(r"shipped folded")

# Text length after dropping boilerplate
body = (c.str.replace(r"please see photos? for details\.?", "", regex=True)
         .str.replace(r"please note, due to the size, this print may be shipped (?:rolled|folded)[^.]*\.?", "", regex=True)
         .str.replace(r"^[^.]*(?:detail|no issues to report)[^.]*\.?", "", regex=True)   # opening grade sentence
         .str.strip())
both["body"] = body
both["n_sentences"] = body.str.count(r"\.") + body.ne("").astype(int) - body.str.endswith(".").astype(int)
both["n_chars"] = body.str.len()

tr = both[both["split"] == "train"].reset_index(drop=True)
te = both[both["split"] == "test"].reset_index(drop=True)
tr["y"] = train["y"].to_numpy()

# Net of artist: residual from the artist's train mean (in-sample, exploration only)
art_path = OUT_DIR / "artist_clean.csv"
if art_path.exists():
    art = pd.read_csv(art_path)
    tr["artist"] = tr.merge(art[["row_id", "split", "artist_name"]], on=["row_id", "split"],
                            how="left")["artist_name"].to_numpy()
    tr["resid"] = tr["y"] - tr.groupby("artist")["y"].transform("mean")
else:
    print("Note: Output/artist_clean.csv not found; net-of-artist column skipped.\n")
    tr["resid"] = np.nan


def summarize(cols):
    rows = []
    for col in cols:
        m = tr[col].astype(bool)
        rows.append({"feature": col, "train_share": m.mean(), "test_share": te[col].astype(bool).mean(),
                     "n_train": int(m.sum()), "mean_y": tr.loc[m, "y"].mean(),
                     "diff": tr.loc[m, "y"].mean() - y_bar,
                     "diff_net_of_artist": tr.loc[m, "resid"].mean() - tr.loc[~m, "resid"].mean()})
    return pd.DataFrame(rows).round(3)


# ---------------------------------------------------------------- report
print(f"Train lots: {len(tr):,}   Test lots: {len(te):,}   Overall mean ln(price): {y_bar:.3f}")
print(f"Missing condition: train {tr['missing'].mean():.1%}   test {te['missing'].mean():.1%}\n")

# 1. Opening sentence templates
tmpl = tr.groupby("first_sentence")["y"].agg(["size", "mean"])
tmpl["resid_mean"] = tr.groupby("first_sentence")["resid"].mean()
tmpl["test_n"] = both.loc[both["split"] == "test", "first_sentence"].value_counts().reindex(tmpl.index).fillna(0).astype(int)
print("Opening sentences (top 15 by train count):")
print(tmpl.sort_values("size", ascending=False).head(15).round(3).to_string(), "\n")

# 2. Grade
g = tr.groupby("grade").agg(n=("y", "size"), mean_y=("y", "mean"), resid=("resid", "mean"))
g["test_n"] = te["grade"].value_counts().reindex(g.index).fillna(0).astype(int)
print("Grade word in the opening (resid = mean net of artist):")
print(g.sort_values("mean_y").round(3).to_string(), "\n")
print("Color grade x detail grade (train lots, mean y):")
print(tr.pivot_table(index="color_grade", columns="detail_grade", values="y",
                     aggfunc=["size", "mean"]).round(3).to_string(), "\n")

print("Template style (the house's wording changes over time?):")
for col in ["template_this_print", "template_beautiful"]:
    m = tr[col]
    print(f"  {col:<20} train {m.mean():6.1%}   test {te[col].mean():6.1%}   "
          f"mean y {tr.loc[m, 'y'].mean():.3f} vs {tr.loc[~m, 'y'].mean():.3f}   "
          f"net of artist {tr.loc[m, 'resid'].mean() - tr.loc[~m, 'resid'].mean():+.3f}")
print("  Grade x template, mean y (rows: grade):")
print(tr.pivot_table(index="grade", columns="template_this_print", values="y",
                     aggfunc=["size", "mean"]).round(3).to_string(), "\n")

# 3. Format, defect and severity flags
print("Format / defect / severity flags (diff = vs overall mean; net = with vs without, within artist):")
flag_cols = (["no_issues", "color_mentioned", "excellent_condition_overall", "panels_separate", "panels_attached", "multi_print_set",
              "throughout", "shipped_rolled", "shipped_folded"] + defect_cols)
print(summarize(flag_cols).sort_values("diff_net_of_artist").to_string(index=False), "\n")

print("Panels:")
print(tr.groupby("n_panels")["y"].agg(["size", "mean"]).join(
    tr.groupby("n_panels")["resid"].mean().rename("resid")).round(3).to_string(), "\n")
print("Number of defect types mentioned:")
print(tr.groupby(tr["n_defect_types"].clip(upper=6))["y"].agg(["size", "mean"]).join(
    tr.groupby(tr["n_defect_types"].clip(upper=6))["resid"].mean().rename("resid")).round(3).to_string(), "\n")

# 4. Frequent phrases in the body (after removing boilerplate), not covered by the flags above
vec = CountVectorizer(ngram_range=(1, 3), binary=True, min_df=30, token_pattern=r"(?u)\b[\w']+\b")
X_tr = vec.fit_transform(tr["body"])
X_te = vec.transform(te["body"])
cnt = np.asarray(X_tr.sum(0)).ravel()
phr = pd.DataFrame({"phrase": vec.get_feature_names_out(), "train_count": cnt,
                    "test_count": np.asarray(X_te.sum(0)).ravel(),
                    "mean_y": (X_tr.T @ tr["y"].to_numpy()) / cnt,
                    "resid_mean": (X_tr.T @ tr["resid"].fillna(0).to_numpy()) / cnt})
phr["diff"] = phr["mean_y"] - y_bar
phr.sort_values("train_count", ascending=False).to_csv(OUT_DIR / "condition_phrase_counts.csv", index=False)
big = phr[phr["test_count"] >= 10]
big = big.loc[big["resid_mean"].abs().sort_values(ascending=False).index]
print("Phrases (30+ train lots, 10+ test lots) with the largest net-of-artist gap:")
print(big.head(25).round(3).to_string(index=False), "\n")

# 5. Unusual entries: things the parser didn't recognize
odd = tr.loc[tr["grade"].eq("none") & ~tr["missing"], "condition_raw"].value_counts()
print(f"Entries with no recognized grade word: {odd.sum():,} train lots. Most common:")
print(odd.head(10).to_string(), "\n")

keep = (["row_id", "split", "grade", "grade_num", "color_grade", "detail_grade", "color_grade_num",
         "detail_grade_num", "template_this_print", "template_beautiful", "excellent_condition_overall",
         "no_issues", "color_mentioned", "missing", "n_panels",
         "panels_separate", "panels_attached", "multi_print_set", "throughout", "mild_words",
         "shipped_rolled", "shipped_folded", "n_defect_types", "n_sentences", "n_chars", "body"]
        + defect_cols)
both[keep].to_csv(OUT_DIR / "condition_clean.csv", index=False)
print("Saved Output/condition_clean.csv and Output/condition_phrase_counts.csv")