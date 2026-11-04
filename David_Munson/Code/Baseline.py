"""Baseline SSR for the ECON594 competition: predict the average ln(final_bid)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

# Paths relative to this script: competition/Code -> competition/release, competition/Output
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "release"
OUT_DIR = HERE.parent / "Output"
OUT_DIR.mkdir(exist_ok=True)

train = pd.read_csv(DATA_DIR / "train.csv")
y = np.log(train["final_bid"].to_numpy())


def ssr(y_true, y_pred):
    return float(np.sum((y_pred - y_true) ** 2))


def share_removed(y_true, y_pred, baseline_ssr):
    return 1 - ssr(y_true, y_pred) / baseline_ssr


# In-sample: predict the full-sample mean for every lot
base_in = ssr(y, np.full_like(y, y.mean()))
print(f"In-sample baseline SSR: {base_in:,.2f}  (per lot: {base_in / len(y):.4f})")

# Out-of-fold: each fold predicted with the mean of the other folds.
# This is the honest comparison for a model scored the same way.
kf = KFold(n_splits=5, shuffle=True, random_state=0)
oof = np.empty_like(y)
for tr, va in kf.split(y):
    oof[va] = y[tr].mean()
base_oof = ssr(y, oof)
print(f"Out-of-fold baseline SSR: {base_oof:,.2f}")

# Save baseline numbers for later scripts and the report
pd.DataFrame(
    {"metric": ["baseline_ssr_in_sample", "baseline_ssr_oof"], "value": [base_in, base_oof]}
).to_csv(OUT_DIR / "baseline_ssr.csv", index=False)

# Usage later: share_removed(y, your_oof_predictions, base_oof)