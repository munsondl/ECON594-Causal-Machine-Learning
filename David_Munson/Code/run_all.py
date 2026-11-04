"""Run the whole pipeline, from the raw data to predictions.csv.

    python run_all.py               # everything
    python run_all.py --skip-fetch  # reuse External Data/artist_fame.csv instead of going online

Expects train.csv and test.csv in ../release. Steps run in order, each as its own script:
clean each column -> collect artist fame data -> build features -> validate, fit and predict.
Writes the cleaned data and results to ../Output and copies the predictions to ../predictions.csv.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STEPS = [
    ("Clean artist_info", "artist_info_explore.py"),
    ("Clean series_info", "Series_info_explore.py"),
    ("Clean condition", "Condition_explore.py"),
    ("Clean final_bid, original and pulled_at", "Remaining_var_explore.py"),
    ("Collect artist fame data (needs internet)", "Fetch_artist_fame.py"),
    ("Build features", "Build_features.py"),
    ("Validate, fit and predict", "Model.py"),
]

for name in ["train.csv", "test.csv"]:
    if not (ROOT / "release" / name).exists():
        sys.exit(f"Missing release/{name}. Put the competition data in {ROOT / 'release'} and rerun.")
for folder in ["Output", "External Data"]:
    (ROOT / folder).mkdir(exist_ok=True)

skip_fetch = "--skip-fetch" in sys.argv
env = dict(os.environ, PYTHONIOENCODING="utf-8")
start = time.time()
for i, (label, script) in enumerate(STEPS, 1):
    print(f"\n=== Step {i}/{len(STEPS)}: {label} ({script}) ===", flush=True)
    if script == "Fetch_artist_fame.py" and skip_fetch:
        print("Skipped (--skip-fetch); using the existing External Data files.")
        continue
    t0 = time.time()
    result = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, env=env)
    if result.returncode != 0:
        if script == "Fetch_artist_fame.py" and (ROOT / "External Data" / "artist_fame.csv").exists():
            print("Fetching failed (no internet?). Continuing with the existing External Data/artist_fame.csv.")
            continue
        sys.exit(f"\nStep {i} ({script}) failed. Fix it and rerun; nothing after it was run.")
    print(f"--- done in {(time.time() - t0) / 60:.1f} min", flush=True)

shutil.copy(ROOT / "Output" / "predictions.csv", ROOT / "predictions.csv")
print(f"\nAll steps finished in {(time.time() - start) / 60:.1f} min. Predictions: {ROOT / 'predictions.csv'}")
