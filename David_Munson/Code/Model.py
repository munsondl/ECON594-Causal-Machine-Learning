"""Validate on forward-in-time blocks, then fit on all of train and predict test.

Run after build_features.py. Saves to Output/:
  validation_results.csv       share of SSR removed by each model and validation scheme
  holdout_errors.csv           every lot in the final holdout with its prediction and error
  permutation_importance.csv   which features the GBM relies on (final holdout)
  predictions.csv              test.csv with a `prediction` column (predicted ln(final_bid))

Validation design: test lots were captured strictly after every train lot, so train is split
by pulled_at into forward blocks. Each block is predicted from the lots before it
(40% -> next 20%, 60% -> next 20%, 80% -> last 20%). The ridge/GBM blend weights are chosen on
the first two blocks and scored on the last, so the headline number is out of sample.
Random 5-fold CV is reported only for comparison.

Models: ridge on TF-IDF text; GBM (averaged over several seeds) on structured features,
target encodings and a nearest-neighbour price feature; blend of the two.
"""
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))   # silences a Windows warning

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "release"
OUT_DIR = HERE.parent / "Output"
SEED = 0
BLOCKS = [(0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]    # (share of train used to fit, end of validation block)
N_SEEDS = 3                  # GBMs averaged
KNN_K = 5                    # neighbours in the similar-listing price feature
ALPHAS = [0.3, 1, 3, 10, 30]
WEIGHT_GRID = np.linspace(0, 1, 11)              # candidate weights on ridge in the blend
HALFLIFE_DAYS = 30           # final fit: weight recent lots more (e.g. 30); None = equal weights
TRY_HALFLIFE = 30            # recency weighting tried as an experiment on the final holdout
FAME_COLS = ["has_wiki", "log_wiki_length", "log_wiki_pageviews", "log_aic_count"]
UNSEEN_VARIANTS = {                      # models tried for lots by artists not in the training data
    "same model": {},
    "same model, no fame": dict(drop=FAME_COLS),
    "artist-blind": dict(blind=True),
    "artist-blind, no fame": dict(blind=True, drop=FAME_COLS),
}
RUN_RANDOM_CV = True         # random 5-fold CV for comparison (slower)

df = pd.read_csv(OUT_DIR / "features.csv", low_memory=False)
df["pulled_at"] = pd.to_datetime(df["pulled_at"])
TEXT = ["link_text", "artist_info", "series_info", "condition"]
KEYS = {"artist_name": 10, "series_id": 10, "title_key": 5}      # key -> smoothing strength
NUM = [c for c in df.columns if c not in ["row_id", "split", "y", "pulled_at"] + TEXT + list(KEYS)]
for k in KEYS:
    df[k] = df[k].fillna("__none__").astype(str)
TOKEN = r"(?u)\b[\w']+\b"


# ---------------------------------------------------------------- helpers
def ssr(y, p):
    return float(np.sum((p - y) ** 2))


def tag(s):
    return s.str.replace(r"\W+", "_", regex=True)


def text_of(d, blind=False):
    art = "" if blind else " ART_" + tag(d["artist_name"])
    return (d["link_text"].fillna("") + art + " SER_" + tag(d["series_id"])
            + " " + d["series_info"].fillna("") + " " + d["condition"].fillna(""))


def title_of(d, blind=False):
    return d["link_text"].fillna("") + ("" if blind else " ART_" + tag(d["artist_name"]))


def target_encode(key_tr, y, key_o, m):
    """Smoothed mean of y by category. Training rows get out-of-fold values (their own price
    never enters their own encoding); other rows use all training rows. Unseen -> overall mean."""
    g = y.mean()

    def stats(keys, yy):
        s = pd.DataFrame({"k": keys, "y": yy}).groupby("k")["y"].agg(["sum", "count"])
        return (s["sum"] + m * g) / (s["count"] + m), s["count"]

    enc, n = np.full(len(key_tr), g), np.zeros(len(key_tr))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(key_tr):
        mean, cnt = stats(key_tr.iloc[a].values, y[a])
        kb = key_tr.iloc[b]
        enc[b], n[b] = kb.map(mean).fillna(g).values, kb.map(cnt).fillna(0).values
    mean, cnt = stats(key_tr.values, y)
    return (enc, n), (key_o.map(mean).fillna(g).values, key_o.map(cnt).fillna(0).values)


def knn_features(ref_X, ref_y, X, k=KNN_K):
    """Similarity-weighted mean y of the k most similar reference listings, and the top similarity.
    Rows of ref_X and X are L2-normalised TF-IDF vectors, so a dot product is a cosine."""
    g = ref_y.mean()
    mean, top = np.empty(X.shape[0]), np.empty(X.shape[0])
    for s in range(0, X.shape[0], 1000):
        sim = (X[s:s + 1000] @ ref_X.T).toarray()
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        sk = np.take_along_axis(sim, idx, axis=1)
        mean[s:s + 1000] = ((ref_y[idx] * sk).sum(1) + 0.1 * g) / (sk.sum(1) + 0.1)   # no match -> g
        top[s:s + 1000] = sk.max(1)
    return mean, top


def knn_oof(X, y):
    """Out-of-fold neighbour features for the training rows themselves."""
    mean, top = np.empty(len(y)), np.empty(len(y))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(X):
        mean[b], top[b] = knn_features(X[a], y[a], X[b])
    return mean, top


def pick_alpha(X, y, times):
    """Choose the ridge penalty on the latest 20% of the training rows (time order)."""
    order = np.argsort(times)
    cut = int(len(order) * 0.8)
    a, b = order[:cut], order[cut:]
    scores = {al: ssr(y[b], Ridge(alpha=al).fit(X[a], y[a]).predict(X[b])) for al in ALPHAS}
    return min(scores, key=scores.get)


def gbm(seed):
    return HistGradientBoostingRegressor(learning_rate=0.04, max_iter=2000, max_leaf_nodes=31,
                                         min_samples_leaf=20, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=50, random_state=seed)


def fit_predict(tr, other, drop=(), halflife=None, blind=False, seeds=N_SEEDS):
    """Fit ridge and GBM on `tr`; return predictions for `other` plus the fitted GBM and its inputs.
    drop: numeric columns to leave out.  halflife: weight recent training lots (half-life, days).
    blind: ignore which artist it is (identity features), keeping what carries over to new artists:
    dates, era, fame, title, series, condition."""
    y = tr["y"].to_numpy()
    out = {"mean": np.full(len(other), y.mean()),
           "unseen": ~other["artist_name"].isin(set(tr["artist_name"])).to_numpy()}

    # 1. Ridge on TF-IDF of all text
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=TOKEN)
    Xt = vec.fit_transform(text_of(tr, blind))
    Xo = vec.transform(text_of(other, blind))
    alpha = pick_alpha(Xt, y, tr["pulled_at"].to_numpy())
    out["ridge"] = Ridge(alpha=alpha).fit(Xt, y).predict(Xo)

    # 2. Structured features + target encodings + similar-listing price
    drop = set(drop) | ({"artist_freq"} if blind else set())
    num = [c for c in NUM if c not in drop and tr[c].notna().any()]
    F_tr, F_o = tr[num].copy(), other[num].copy()
    for key, m in KEYS.items():
        if blind and key == "artist_name":
            continue
        (e, n), (e_o, n_o) = target_encode(tr[key], y, other[key], m)
        F_tr[f"te_{key}"], F_tr[f"n_{key}"] = e, n
        F_o[f"te_{key}"], F_o[f"n_{key}"] = e_o, n_o
    kvec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=TOKEN)
    Kt = kvec.fit_transform(title_of(tr, blind))
    F_tr["knn_mean"], F_tr["knn_top"] = knn_oof(Kt, y)
    F_o["knn_mean"], F_o["knn_top"] = knn_features(Kt, y, kvec.transform(title_of(other, blind)))

    # 3. GBM averaged over seeds
    w = None
    if halflife:
        age = (tr["pulled_at"].max() - tr["pulled_at"]).dt.total_seconds() / 86400
        w = 0.5 ** (age / halflife).to_numpy()
    models = [gbm(SEED + i).fit(F_tr, y, sample_weight=w) for i in range(seeds)]
    out["gbm"] = np.mean([m.predict(F_o) for m in models], axis=0)
    return out, {"alpha": alpha, "iters": [m.n_iter_ for m in models], "model": models[0], "X": F_o}


def blend(out, w):
    """w = (weight on ridge for seen artists, weight for unseen artists); the rest goes to the GBM."""
    wv = np.where(out["unseen"], w[1], w[0])
    return wv * out["ridge"] + (1 - wv) * out["gbm"]


def best_weight(y, out):
    """Weight on ridge (rest on GBM) that minimises SSR."""
    return min(WEIGHT_GRID, key=lambda w: ssr(y, w * out["ridge"] + (1 - w) * out["gbm"]))


def combine(main, unseen_model):
    """Use the unseen-artist model's predictions for lots whose artist is not in the training data."""
    m = main["unseen"]
    return {**main, "ridge": np.where(m, unseen_model["ridge"], main["ridge"]),
            "gbm": np.where(m, unseen_model["gbm"], main["gbm"])}


def score_rows(label, y, out, w):
    """Share of SSR removed vs. the training mean, overall and on unseen-artist lots."""
    preds = {"mean": out["mean"], "ridge": out["ridge"], "gbm": out["gbm"], "blend": blend(out, w)}
    un, rows = out["unseen"], []
    for name, p in preds.items():
        rows.append({"scheme": label, "model": name, "n": len(y),
                     "share_removed": 1 - ssr(y, p) / ssr(y, out["mean"]),
                     "unseen_share_removed": (1 - ssr(y[un], p[un]) / ssr(y[un], out["mean"][un]))
                     if un.any() else np.nan})
    return [r for r in rows if r["model"] != "mean"]


def diagnose(val, out, w, X):
    """Where does the remaining holdout error sit? X = the GBM's feature table for `val`."""
    y, p = val["y"].to_numpy(), blend(out, w)
    sq = (p - y) ** 2
    price = pd.qcut(y, 4, labels=["cheapest quarter", "2nd quarter", "3rd quarter", "priciest quarter"])
    groups = {"unseen artist": out["unseen"], "clearance listing": val["lt_clearance_any"].eq(1).to_numpy(),
              "no series": val["series_missing"].eq(1).to_numpy(), "reprint (original=0)": val["original"].eq(0).to_numpy()}
    groups.update({str(q): np.asarray(price == q) for q in price.categories})
    rows = [{"group": "all lots", "n": len(y), "share_of_total_SSR": 1.0,
             "share_removed": 1 - sq.sum() / ssr(y, out["mean"])}]
    for name, m in groups.items():
        if not m.any():
            continue
        rows.append({"group": name, "n": int(m.sum()), "share_of_total_SSR": sq[m].sum() / sq.sum(),
                     "share_removed": 1 - sq[m].sum() / ssr(y[m], out["mean"][m])})
    print("\nWhere the final-holdout error sits (blend):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    err = val[["row_id", "link_text", "artist_name", "y"]].assign(
        prediction=p, error=p - y, sq_error=sq, n_same_title_in_fit=X["n_title_key"],
        title_similarity=X["knn_top"], title_freq=X["title_freq"])
    err.to_csv(OUT_DIR / "holdout_errors.csv", index=False)
    top = err.sort_values("sq_error", ascending=False).head(15)
    top = top.assign(link_text=top["link_text"].str.slice(0, 45), artist_name=top["artist_name"].str.slice(0, 16))
    print("\n15 largest misses (y and prediction are ln price; n_same_title_in_fit = earlier lots with this exact title):")
    print(top[["link_text", "artist_name", "y", "prediction", "n_same_title_in_fit", "title_similarity",
               "title_freq"]].round(2).to_string(index=False))


# ---------------------------------------------------------------- 1. forward blocks
tr_all = df[df["split"] == "train"].sort_values("pulled_at").reset_index(drop=True)
te = df[df["split"] == "test"].reset_index(drop=True)
n = len(tr_all)
blocks = []
for lo, hi in BLOCKS:
    fit, val = tr_all.iloc[:int(n * lo)], tr_all.iloc[int(n * lo):int(n * hi)]
    out, info = fit_predict(fit, val)
    blocks.append((val, out, info))
    print(f"Block: fit on {len(fit):,} lots to {fit['pulled_at'].max():%Y-%m-%d}, predict {len(val):,} lots "
          f"to {val['pulled_at'].max():%Y-%m-%d}  (ridge alpha {info['alpha']}, GBM iterations {info['iters']}, "
          f"{out['unseen'].sum()} unseen-artist lots)")

# Blend weight from the earlier blocks only, so the last block is a clean test of it
earlier = blocks[:-1]
W_SEEN = best_weight(np.concatenate([v["y"].to_numpy() for v, _, _ in earlier]),
                     {k: np.concatenate([o[k] for _, o, _ in earlier]) for k in ["ridge", "gbm"]})
W_MAIN = (W_SEEN, W_SEEN)
print(f"\nRidge weight in the blend, chosen on the earlier blocks: {W_SEEN:.1f}")

rows = []
for i, (val, out, _) in enumerate(blocks, 1):
    label = f"forward block {i}" + (" (final holdout)" if i == len(blocks) else " (weight tuned here)")
    rows += score_rows(label, val["y"].to_numpy(), out, W_MAIN)
slopes = [np.polyfit(blend(o, W_MAIN), v["y"].to_numpy(), 1)[0] for v, o, _ in blocks]
print("Calibration slope of actual ln price on the blend's prediction, by block "
      f"(above 1 = predictions too compressed): {', '.join(f'{s:.2f}' for s in slopes)}")

# ---------------------------------------------------------------- 2. experiments on the final holdout
val, out_main, info = blocks[-1]
fit = tr_all.iloc[:int(n * BLOCKS[-1][0])]
y_val = val["y"].to_numpy()
for label, kw in [("final holdout, without fame features", dict(drop=FAME_COLS)),
                  (f"final holdout, recency half-life {TRY_HALFLIFE}d", dict(halflife=TRY_HALFLIFE))]:
    o, _ = fit_predict(fit, val, **kw)
    rows += score_rows(label, y_val, o, W_MAIN)

# ---------------------------------------------------------------- 3. random 5-fold (comparison)
if RUN_RANDOM_CV:
    keys = ["mean", "ridge", "gbm", "unseen"]
    oof = {k: np.empty(n, dtype=bool if k == "unseen" else float) for k in keys}
    for i, (a, b) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(tr_all), 1):
        o, _ = fit_predict(tr_all.iloc[a], tr_all.iloc[b])
        for k in keys:
            oof[k][b] = o[k]
        print(f"  random CV fold {i}/5 done")
    rows += score_rows("random 5-fold CV (optimistic)", tr_all["y"].to_numpy(), oof, W_MAIN)

# ---------------------------------------------------------------- 4. new artists
# Hold out all lots of an artist together, so every scored lot is by an artist the model has never
# seen (far more lots than the ~60 per forward block). Placeholder artists are not scored. This
# picks the model and blend weight used for unseen artists in the test set.
print("\nLeave-artist-out CV:")
best_name, best_share, W_UN = None, -np.inf, None
for name, kw in UNSEEN_VARIANTS.items():
    parts = []
    for a, b in GroupKFold(5).split(tr_all, groups=tr_all["artist_name"]):
        held = tr_all.iloc[b]
        held = held[held["placeholder"] == 0]
        o, _ = fit_predict(tr_all.iloc[a], held, seeds=1, **kw)
        parts.append((held["y"].to_numpy(), o))
    y_lao = np.concatenate([p[0] for p in parts])
    o_lao = {k: np.concatenate([p[1][k] for p in parts]) for k in ["mean", "ridge", "gbm", "unseen"]}
    w = best_weight(y_lao, o_lao)
    r = score_rows(f"leave-artist-out CV: {name}", y_lao, o_lao, (w, w))
    rows += r
    share = next(x["share_removed"] for x in r if x["model"] == "blend")
    print(f"  {name}: blend removes {share:.3f} (ridge weight {w:.1f})")
    if share > best_share:
        best_name, best_share, W_UN = name, share, w
print(f"Model for unseen artists: {best_name}")
W = (W_SEEN, W_UN)
kw_un = UNSEEN_VARIANTS[best_name]

# Final holdout with that model used for its unseen-artist lots
o_un = fit_predict(fit, val, **kw_un)[0] if kw_un else out_main
out_final = combine(out_main, o_un)
rows += score_rows("final holdout, with unseen-artist model", y_val, out_final, W)

res = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print("\nShare of SSR removed (vs predicting the training mean):")
print(res.round(4).to_string(index=False))
res.to_csv(OUT_DIR / "validation_results.csv", index=False)

# ---------------------------------------------------------------- 5. diagnostics
diagnose(val, out_final, W, info["X"])
pi = permutation_importance(info["model"], info["X"], y_val, n_repeats=3, random_state=SEED,
                            scoring="neg_mean_squared_error")
imp = (pd.DataFrame({"feature": info["X"].columns, "mse_increase": pi.importances_mean})
         .sort_values("mse_increase", ascending=False))
imp.to_csv(OUT_DIR / "permutation_importance.csv", index=False)
print("\nTop 15 features (increase in holdout MSE when shuffled, GBM):")
print(imp.head(15).round(4).to_string(index=False))

# ---------------------------------------------------------------- 6. final fit and test predictions
print(f"\nRefitting on all {n:,} train lots (recency half-life: {HALFLIFE_DAYS})...")
final_main = fit_predict(tr_all, te, halflife=HALFLIFE_DAYS)[0]
final_un = fit_predict(tr_all, te, halflife=HALFLIFE_DAYS, **kw_un)[0] if kw_un else final_main
final = combine(final_main, final_un)
pred = pd.DataFrame({"row_id": te["row_id"], "prediction": blend(final, W)})
raw_test = pd.read_csv(DATA_DIR / "test.csv")                       # original rows and order
sub = raw_test.merge(pred, on="row_id", how="left", validate="one_to_one")
assert len(sub) == len(raw_test) and sub["prediction"].notna().all()
sub.to_csv(OUT_DIR / "predictions.csv", index=False)
print(f"Saved Output/predictions.csv ({len(sub):,} rows; prediction = ln(final_bid)). "
      f"Mean prediction {sub['prediction'].mean():.3f}; {final['unseen'].sum()} lots by unseen artists")