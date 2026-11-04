# ECON594 prediction competition - David Munson

- `predictions.csv`  test.csv with a `prediction` column (predicted ln(final_bid)), same rows and order
- `report.pdf`       4-page-limit report (3 pages)
- `Code/`            all scripts; every path is relative to the script's own folder
- `release/`         train.csv and test.csv, unmodified (nothing is written here)
- `Output/`          cleaned columns, features and results are written here
- `External Data/`   artist fame data (Wikipedia, Art Institute of Chicago), its sources table, and the hand-picked
                     Wikipedia titles (`wiki_overrides.csv`). The collection date of each variable is in
                     `sources_artist_fame.csv`. No source contains auction prices.

To reproduce everything (Python 3, `pip install -r requirements.txt`), run one command from the Code folder:

    python run_all.py

It runs these scripts in order, stopping if one fails: `artist_info_explore.py`, `Series_info_explore.py`,
`Condition_explore.py`, `Remaining_var_explore.py` (clean each column), `Fetch_artist_fame.py` (collects the
Wikipedia and Art Institute data; needs internet, but results are cached in `External Data/`),
`Build_features.py` (merges everything into Output/features.csv) and `Model.py` (validation, then fits on all of
train and predicts). It takes about 15-30 minutes, mostly the model. Use `python run_all.py --skip-fetch` to reuse
the supplied `External Data/artist_fame.csv` without going online. The final predictions are written to
`Output/predictions.csv` and copied to `predictions.csv` in this folder.

`Baseline.py` (mean-prediction SSR) and `link_text_phrases.py` (phrase counts) are exploration helpers and are
not part of the pipeline.
