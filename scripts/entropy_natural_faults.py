"""Does predictive entropy detect the two 'natural' sensor faults?

The paper shows entropy rises under injected faults (AUROC 0.76-0.82 for
dropout). Here we test the two suspected real anomalies, zero GPU, from stored
per-window logits (results/runs/*/predictions.npz):

  - fold loso_3  (test = sbj_2, arm signal outlier)
  - fold loso_10 (test = sbj_9, left-leg signal outlier)

Analyses per model x config:
  A. fold-level mean entropy: is the affected fold elevated for the affected
     configs but NOT for control configs on the same fold?
  B. window-level AUROC: entropy separating affected-fold windows from all
     other folds' windows (same config) — comparable to injected-fault AUROC.
  C. within the affected fold: AUROC of entropy for error detection
     (correct vs incorrect windows).
  D. sham control: same AUROC for loso_6 (sbj_5, a globally hard subject with
     no sensor anomaly) — entropy may rise for hard subjects generally.

Outputs: results/entropy_natural_faults_folds.csv,
         results/entropy_natural_faults_auroc.csv; printed report.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "results")
RUNS = os.path.join(RESULTS, "runs")

MODELS = ["cnn", "transformer", "whar:TINYHAR"]
ARM_CONFIGS = ["ra", "la", "ra+rl", "ra+la", "rl+la", "ra+rl+la", "ra+rl+ll+la"]
LEG_CONFIGS = ["rl", "ll", "rl+ll"]
LL_CONFIGS = ["ll", "rl+ll", "ra+rl+ll", "ra+ll+la", "rl+ll+la", "ra+rl+ll+la"]
AFFECTED = {"loso_3": ARM_CONFIGS, "loso_10": LL_CONFIGS}
SHAM_FOLD = "loso_6"


def entropy_from_logits(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(axis=1)


def auroc(scores, labels):
    """Mann-Whitney AUROC; labels: 1 = positive class."""
    labels = np.asarray(labels).astype(bool)
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


summ = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
summ = summ[summ.get("epochs", 50) != 3]
summ["fault"] = summ["fault"].fillna("clean")
summ = summ[(summ.fault == "clean") & (summ.rate_hz == 50)]
runs = summ[["run_id", "model", "sensor_config", "split"]].drop_duplicates()
runs = runs[runs.model.isin(MODELS)]
print("runs selected:", len(runs))
print("runs per (model,config,split) distribution:",
      runs.groupby(["model", "sensor_config", "split"]).size().value_counts().to_dict())

# ---- load per-window entropy for all selected runs (cache in memory) ----
cache = {}
for r in runs.itertuples():
    p = os.path.join(RUNS, r.run_id, "predictions.npz")
    if not os.path.exists(p):
        continue
    d = np.load(p)
    logits = d["logits"].astype(np.float64)
    H = entropy_from_logits(logits)
    correct = (logits.argmax(axis=1) == d["y_true"]).astype(int)
    cache[r.run_id] = (H, correct)
print("loaded predictions for", len(cache), "runs")

# ---- A: fold-level mean entropy ----
rows = []
for r in runs.itertuples():
    if r.run_id not in cache:
        continue
    H, correct = cache[r.run_id]
    rows.append({"model": r.model, "config": r.sensor_config, "split": r.split,
                 "run_id": r.run_id, "mean_entropy": H.mean(),
                 "accuracy": correct.mean(), "n_windows": len(H)})
folds = pd.DataFrame(rows)
folds.to_csv(os.path.join(RESULTS, "entropy_natural_faults_folds.csv"), index=False)

print("\n== A: fold-level mean entropy (cnn) — affected folds marked ==")
for cfg in ARM_CONFIGS + LEG_CONFIGS:
    sub = folds[(folds.model == "cnn") & (folds.config == cfg)]
    if len(sub) == 0:
        continue
    g = sub.groupby("split").mean_entropy.mean()
    mark3 = " *" if "loso_3" in g.index else ""
    mark10 = " *" if "loso_10" in g.index else ""
    print(f"  {cfg:12s} loso_3={g.get('loso_3', np.nan):.3f}{mark3}  loso_10={g.get('loso_10', np.nan):.3f}{mark10}"
          f"  other-folds mean={g.drop(index=['loso_3', 'loso_10'], errors='ignore').mean():.3f}")

# ---- B/C/D: window-level AUROCs ----
rows = []
for model in MODELS:
    for cfg in sorted(set(ARM_CONFIGS + LEG_CONFIGS + LL_CONFIGS)):
        sub = runs[(runs.model == model) & (runs.sensor_config == cfg)]
        if len(sub) == 0:
            continue
        # gather per-run window arrays keyed by split
        per_split = {}
        for r in sub.itertuples():
            if r.run_id not in cache:
                continue
            per_split.setdefault(r.split, []).append(cache[r.run_id])
        if len(per_split) < 10:
            continue
        for target, kind in [("loso_3", "sbj_2 arm-outlier fold"), ("loso_10", "sbj_9 ll-outlier fold"),
                             (SHAM_FOLD, "sham: sbj_5 hard-subject fold")]:
            if target not in per_split:
                continue
            H_t = np.concatenate([h for h, c in per_split[target]])
            C_t = np.concatenate([c for h, c in per_split[target]])
            H_o = np.concatenate([h for s, lst in per_split.items() if s != target for h, c in lst])
            # B: separate target fold from other folds
            scores = np.concatenate([H_t, H_o])
            labels = np.concatenate([np.ones(len(H_t)), np.zeros(len(H_o))])
            auroc_fold = auroc(scores, labels)
            # C: within target fold, error detection
            auroc_err = auroc(H_t, 1 - C_t) if C_t.min() != C_t.max() else np.nan
            rows.append({"model": model, "config": cfg, "target_fold": target, "kind": kind,
                         "auroc_fold_separation": auroc_fold,
                         "auroc_error_within_fold": auroc_err,
                         "mean_entropy_target": H_t.mean(),
                         "mean_entropy_others": H_o.mean(),
                         "accuracy_target": C_t.mean()})
au = pd.DataFrame(rows)
au.to_csv(os.path.join(RESULTS, "entropy_natural_faults_auroc.csv"), index=False)

print("\n== B/C/D: window-level AUROCs ==")
for target in ["loso_3", "loso_10", SHAM_FOLD]:
    print(f"\n-- target {target} --")
    sub = au[au.target_fold == target]
    for model in MODELS:
        m = sub[sub.model == model]
        if len(m) == 0:
            continue
        print(f"  {model}:")
        for r in m.itertuples():
            print(f"    {r.config:12s} AUROC(fold sep)={r.auroc_fold_separation:.3f}  "
                  f"AUROC(error within)={r.auroc_error_within_fold:.3f}  "
                  f"H_target={r.mean_entropy_target:.3f} vs H_others={r.mean_entropy_others:.3f}  "
                  f"acc={r.accuracy_target:.3f}")
