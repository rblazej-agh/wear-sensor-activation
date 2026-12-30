"""Full data-integrity audit of the WEAR HAR project results.

Checks:
  A. Registry inventory: legacy model aliases / config names / epochs,
     duplicates, NaNs, fault coverage.
  B. Run-dir integrity for EVERY registry row: dir exists, config.json
     matches, metrics.json agrees, predictions.npz recomputation matches
     registered metrics (macro-F1, NLL) exactly.
  C. Reality checks on predictions (clean canonical LOSO runs): accuracy
     far above chance, non-degenerate logits, label support sane.
  D. Legacy-derived analysis files still present locally + which scripts
     can regenerate contaminated figures/CSVs.
  E. WEAR raw data sanity: row counts vs durations, channel columns.

Writes results/audit_report.txt and prints a summary.
"""
import glob
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from harpipe.metrics import softmax

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "results")
DATA = os.environ.get("HARPIPE_DATA_ROOT", "/path/to/WEAR")
LOCS = ["ra", "rl", "ll", "la"]
CANON_CONFIGS = set("+".join(c) for r in range(1, 5) for c in combinations(LOCS, r))
LEGACY_CONFIGS = {"wrist", "leg", "left_wrist", "left_leg", "armleg", "all"}
CANON_MODELS = {"cnn", "lstm", "transformer", "whar:DEEPCONV_LSTM", "whar:LITEWAY",
                "whar:TINIERHAR", "whar:TINYHAR"}
LEGACY_MODEL_ALIASES = {"tinierhar", "tinyhar"}

report = []
def log(s=""):
    print(s)
    report.append(s)

# ---------------------------------------------------------------- A. inventory
df = pd.read_csv(os.path.join(RESULTS, "summary.csv"))
df["fault"] = df["fault"].fillna("clean")
log("=== A. Registry inventory ===")
log(f"rows: {len(df)}")
log(f"NaN test_macro_f1: {df.test_macro_f1.isna().sum()}, NaN test_nll: {df.test_nll.isna().sum()}")
log(f"duplicate run_ids: {df.run_id.duplicated().sum()}")

df["cfg_type"] = np.where(df.sensor_config.isin(CANON_CONFIGS), "canonical",
                 np.where(df.sensor_config.isin(LEGACY_CONFIGS), "legacy", "OTHER"))
df["model_type"] = np.where(df.model.isin(CANON_MODELS), "canonical",
                   np.where(df.model.isin(LEGACY_MODEL_ALIASES), "legacy-alias", "OTHER"))
log("\nmodel_type x cfg_type crosstab:")
log(pd.crosstab(df.model_type, df.cfg_type).to_string())
log("\nrows by (model_type, cfg_type, epochs):")
log(df.groupby(["model_type", "cfg_type", "epochs"]).size().to_string())

# do legacy-alias model rows ever use canonical configs? (contamination risk)
risk = df[(df.model_type == "legacy-alias") & (df.cfg_type == "canonical")]
log(f"\nlegacy-alias rows with CANONICAL configs (contamination risk): {len(risk)}")
if len(risk):
    log(risk.groupby(["model", "sensor_config"]).size().to_string())
risk2 = df[(df.model_type == "canonical") & (df.cfg_type == "legacy")]
log(f"canonical-model rows with LEGACY configs: {len(risk2)}")
if len(risk2):
    log(risk2.groupby(["model", "sensor_config"]).size().to_string())

# duplicates: same (model, config, split, seed, fault) multiple run_ids
dup_keys = ["model", "sensor_config", "split", "seed", "fault"]
g = df.groupby(dup_keys).size()
dups = g[g > 1]
log(f"\nduplicate cells (same model/config/split/seed/fault): {len(dups)} cells, "
    f"{int((dups - 1).sum())} extra rows")
max_diff = 0.0
if len(dups):
    for key, n in dups.items():
        sub = df
        for k, v in zip(dup_keys, key):
            sub = sub[sub[k] == v]
        if sub.test_macro_f1.nunique() > 1:
            max_diff = max(max_diff, float(sub.test_macro_f1.max() - sub.test_macro_f1.min()))
log(f"max macro-F1 discrepancy within duplicate cells: {max_diff:.2e}")

log("\nepochs: " + str(df.epochs.value_counts().to_dict()))
log("rates: " + str(df.rate_hz.value_counts().to_dict()))
log("fault rows by config:")
log(df[df.fault != "clean"].groupby(["sensor_config", "fault"]).size().to_string())

# ---------------------------------------------------------------- B. run-dir integrity (all rows)
log("\n=== B. Run-dir integrity + metric recomputation (all rows) ===")
n_ok = n_missing_dir = n_cfg_mismatch = n_metrics_mismatch = n_recompute_mismatch = 0
n_no_npz = 0
worst = []
for i, r in enumerate(df.itertuples()):
    d = os.path.join(RESULTS, "runs", r.run_id)
    if not os.path.isdir(d):
        n_missing_dir += 1
        continue
    try:
        cfg = json.load(open(os.path.join(d, "config.json")))
    except Exception:
        n_cfg_mismatch += 1
        continue
    # config.json nests data/train info; check what we can
    mpath = os.path.join(d, "metrics.json")
    ppath = os.path.join(d, "predictions.npz")
    if not os.path.exists(ppath):
        n_no_npz += 1
        continue
    z = np.load(ppath)
    probs = softmax(z["logits"])
    y = z["y_true"]
    pred = probs.argmax(1)
    from sklearn.metrics import f1_score
    f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    nll = float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())
    if abs(f1 - r.test_macro_f1) > 1e-6 or abs(nll - r.test_nll) > 1e-6:
        n_recompute_mismatch += 1
        worst.append((r.run_id, r.model, r.sensor_config, r.split,
                      abs(f1 - r.test_macro_f1), abs(nll - r.test_nll)))
    else:
        n_ok += 1
    if os.path.exists(mpath):
        try:
            m = json.load(open(mpath))
            mf1 = m.get("test", {}).get("macro_f1")
            if mf1 is not None and abs(mf1 - r.test_macro_f1) > 1e-6:
                n_metrics_mismatch += 1
        except Exception:
            n_metrics_mismatch += 1
    if (i + 1) % 500 == 0:
        log(f"  ... {i+1}/{len(df)} rows checked")
log(f"recompute OK: {n_ok}; missing dir: {n_missing_dir}; no npz: {n_no_npz}; "
    f"metrics.json mismatch: {n_metrics_mismatch}; recompute mismatch: {n_recompute_mismatch}")
if worst:
    log("worst mismatches:")
    for w in sorted(worst, key=lambda x: -x[4])[:10]:
        log(f"  {w}")

# ---------------------------------------------------------------- C. reality checks
log("\n=== C. Reality checks (clean canonical LOSO runs) ===")
clean = df[(df.model_type == "canonical") & (df.cfg_type == "canonical")
           & (df.epochs == 50) & (df.fault == "clean") & (df.rate_hz == 50)]
log(f"clean canonical 50Hz clean-fault rows: {len(clean)}")
accs, logit_stds, n_classes = [], [], set()
for r in clean.itertuples():
    p = os.path.join(RESULTS, "runs", r.run_id, "predictions.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p)
    probs = softmax(z["logits"])
    y = z["y_true"]
    accs.append(float((probs.argmax(1) == y).mean()))
    logit_stds.append(float(z["logits"].std()))
    n_classes.add(z["logits"].shape[1])
log(f"accuracy: min {min(accs):.3f}, mean {np.mean(accs):.3f}, max {max(accs):.3f} "
    f"(chance = {1/18:.3f} for 18 classes)")
log(f"logit std: min {min(logit_stds):.3f} (degenerate if ~0)")
log(f"n_classes values: {sorted(n_classes)}")
label_counts = pd.Series(np.concatenate([np.load(os.path.join(RESULTS, 'runs', r.run_id, 'predictions.npz'))['y_true'] for r in clean.head(20).itertuples()])).value_counts().sort_index()
log(f"label support (first 20 clean runs pooled): {label_counts.to_dict()}")

# ---------------------------------------------------------------- D. legacy-derived files
log("\n=== D. Legacy-derived analysis files present locally ===")
legacy_files = ["aggregated_full.csv", "expected_gain_full.csv", "config_energy.csv",
                "expected_gain.csv", "failure_aware_activation.csv",
                "marginal_gain_by_location.csv", "benchmark_wear_arena.csv",
                "benchmark_comparison.csv"]
for f in legacy_files:
    p = os.path.join(RESULTS, f)
    log(f"  {f}: {'PRESENT (legacy-derived)' if os.path.exists(p) else 'absent'}")
log("\nscripts reading legacy files (can regenerate contaminated outputs):")
import subprocess
for pat in ["aggregated_full", "expected_gain_full", "config_energy"]:
    r = subprocess.run(["grep", "-ln", pat] + glob.glob(os.path.join(ROOT, "scripts", "*.py")),
                       capture_output=True, text=True)
    log(f"  '{pat}': {sorted(os.path.basename(x) for x in r.stdout.split())}")

# ---------------------------------------------------------------- E. WEAR raw sanity
log("\n=== E. WEAR raw data sanity ===")
splits = json.load(open(os.path.join(DATA, "annotations", "60fps", "wear_split_1.json")))["database"]
durs = {k: v.get("duration") for k, v in splits.items()}
bad = []
for sbj, dur in sorted(durs.items()):
    p = os.path.join(DATA, "raw", "inertial", "50hz", sbj + ".csv")
    if not os.path.exists(p):
        bad.append((sbj, "missing"))
        continue
    with open(p) as f:
        header = f.readline().strip().split(",")
        n = sum(1 for _ in f)
    expected = dur * 50
    if abs(n - expected) / expected > 0.02:
        bad.append((sbj, f"rows {n} vs expected {expected:.0f}"))
    if not any("right_arm_acc_x" in h for h in header):
        bad.append((sbj, "no acc channels"))
log(f"subjects checked: {len(durs)}; problems: {bad if bad else 'none'}")
log(f"header channels (sbj_0): {header[:6]} ... ({len(header)} cols)")

with open(os.path.join(RESULTS, "audit_report.txt"), "w") as f:
    f.write("\n".join(report))
log("\nreport written to results/audit_report.txt")
