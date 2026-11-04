"""Count how often words/phrases appear in link_text (train and test)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "release"
OUT_DIR = HERE.parent / "Output"
OUT_DIR.mkdir(exist_ok=True)

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
train["y"] = np.log(train["final_bid"])

tr_text = train["link_text"].fillna("").str.lower()
te_text = test["link_text"].fillna("").str.lower()

# 1. Exact duplicate titles: full link_text used more than once
exact = (
    pd.DataFrame({
        "train_count": tr_text.value_counts(),
        "test_count": te_text.value_counts(),
    })
    .fillna(0)
    .astype(int)
)
exact["train_mean_y"] = train.groupby(tr_text)["y"].mean()
exact = exact[(exact["train_count"] + exact["test_count"]) > 1]
exact = exact.sort_values("train_count", ascending=False)
exact.index.name = "link_text"
exact.to_csv(OUT_DIR / "link_text_exact_counts.csv")

# 2. Phrases (1-3 words): number of lots containing each phrase
vec = CountVectorizer(
    ngram_range=(1, 3),
    binary=True,                      # count lots, not repeat mentions
    token_pattern=r"(?u)\b[\w']+\b",  # keep numbers (years, chapters) and short words
    min_df=5,                         # phrase must appear in at least 5 train lots
)
X_tr = vec.fit_transform(tr_text)
X_te = vec.transform(te_text)
phrases = vec.get_feature_names_out()

tr_counts = np.asarray(X_tr.sum(axis=0)).ravel()
te_counts = np.asarray(X_te.sum(axis=0)).ravel()

# Mean ln(price) of train lots containing each phrase (exploration only)
y = train["y"].to_numpy()
mean_y = (X_tr.T @ y) / tr_counts

phr = pd.DataFrame({
    "phrase": phrases,
    "n_words": [len(p.split()) for p in phrases],
    "train_count": tr_counts,
    "test_count": te_counts,
    "train_mean_y": mean_y,
    "diff_from_overall": mean_y - y.mean(),
}).sort_values("train_count", ascending=False)
phr.to_csv(OUT_DIR / "link_text_phrase_counts.csv", index=False)

# Console summary
pd.set_option("display.width", 140)
print(f"Train lots: {len(train):,}   Test lots: {len(test):,}")
print(f"Overall mean ln(price): {y.mean():.3f}\n")
print(f"Titles used more than once: {len(exact):,}")
print(exact.head(20), "\n")
for n in (1, 2, 3):
    print(f"Top {n}-word phrases:")
    print(phr[phr["n_words"] == n].head(25).to_string(index=False), "\n")
print("Full tables saved to Output/link_text_exact_counts.csv and Output/link_text_phrase_counts.csv")
