"""Per-subject re-aggregation of the held-out test set (no re-training).

Motivation: the WEAR dataset has 24 recordings but only 22 unique participants
(Bock et al. 2024, doi:10.1145/3699776): sbj_18 and sbj_19 are second
recordings of sbj_0 and sbj_14 (cf. wear_test_0_first/second.json and
wear_test_14_first/second.json). The original test-set evaluation pooled all
six held-out recordings (sbj_18..sbj_23), which mixes genuinely unseen
participants (sbj_20..sbj_23) with second sessions of participants present in
train/val (sbj_18 ~ sbj_0 in val, sbj_19 ~ sbj_14 in train).

This script re-scores the stored per-window predictions (predictions.npz)
per subject, so no model is re-trained:
  - primary result: sbj_20..sbj_23 (genuinely unseen participants)
  - secondary: sbj_18, sbj_19 reported separately (same participant, new session)

Outputs:
  results_testset/testset_by_subject.csv  (long format, per run x subject)
  results_testset/testset_primary.csv     (per model x config aggregation)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from harpipe.data.adapters import WearAdapter
from harpipe.metrics import compute_metrics

RESULTS = os.environ.get("HARPIPE_RESULTS_TESTSET", "results_testset")
DATA_ROOT = os.environ.get("HARPIPE_DATA_ROOT", "/path/to/WEAR")

PRIMARY = ["sbj_20", "sbj_21", "sbj_22", "sbj_23"]  # genuinely unseen participants
SECONDARY = ["sbj_18", "sbj_19"]                     # second sessions of sbj_0 / sbj_14

adapter = WearAdapter(DATA_ROOT)
subject_names = adapter.subjects()  # code -> name, same ordering as windowing cache
print("subject list (code:name):", {i: s for i, s in enumerate(subject_names) if s in PRIMARY + SECONDARY})

summary = pd.read_csv(os.path.join(RESULTS, "summary.csv"))
summary["fault"] = summary["fault"].fillna("clean")
summary = summary.dropna(subset=["test_nll"])
summary = summary[summary.get("epochs", 50) != 3]
summary = summary[summary.fault == "clean"]

rows = []
check_diffs = []
for r in summary.itertuples():
    p = os.path.join(RESULTS, "runs", r.run_id, "predictions.npz")
    if not os.path.exists(p):
        print("missing predictions:", r.run_id)
        continue
    z = np.load(p)
    logits, y_true, codes = z["logits"], z["y_true"], z["subjects"]
    names = np.array([subject_names[c] for c in codes])
    # sanity: pooled recomputation must match the registered metric
    pooled = compute_metrics(y_true, logits)["macro_f1"]
    check_diffs.append(abs(pooled - r.test_macro_f1))
    for sbj in sorted(set(names)):
        m = names == sbj
        met = compute_metrics(y_true[m], logits[m])
        rows.append({
            "run_id": r.run_id, "model": r.model, "sensor_config": r.sensor_config,
            "rate_hz": r.rate_hz, "subject": sbj,
            "macro_f1": met["macro_f1"], "nll": met["nll"], "n_windows": int(m.sum()),
        })

by_subj = pd.DataFrame(rows)
by_subj.to_csv(os.path.join(RESULTS, "testset_by_subject.csv"), index=False)
print(f"max |pooled recomputed - registered| macro-F1: {max(check_diffs):.2e}")

# aggregate per model x config (50 Hz clean runs)
agg_rows = []
sub = by_subj[by_subj.rate_hz == 50]
for (model, cfg), g in sub.groupby(["model", "sensor_config"]):
    piv = g.pivot_table(index="subject", values="macro_f1", aggfunc="mean")
    pooled = g.groupby("subject").apply(
        lambda x: np.average(x.macro_f1, weights=x.n_windows), include_groups=False)
    row = {"model": model, "sensor_config": cfg}
    for sbj in PRIMARY + SECONDARY:
        row[f"f1_{sbj}"] = float(piv["macro_f1"].get(sbj, np.nan))
    row["primary_mean_f1"] = float(np.nanmean([row[f"f1_{s}"] for s in PRIMARY]))
    row["secondary_mean_f1"] = float(np.nanmean([row[f"f1_{s}"] for s in SECONDARY]))
    # pooled over primary subjects' windows
    gp = g[g.subject.isin(PRIMARY)]
    row["primary_pooled_f1"] = float(np.average(gp.macro_f1, weights=gp.n_windows)) if len(gp) else np.nan
    agg_rows.append(row)

prim = pd.DataFrame(agg_rows)
# reference: registered all-6 pooled metric
ref = summary[summary.rate_hz == 50].groupby(["model", "sensor_config"])["test_macro_f1"].mean()
prim["all6_registered_f1"] = [float(ref.get((m, c), np.nan)) for m, c in zip(prim.model, prim.sensor_config)]
prim = prim.sort_values(["model", "sensor_config"])
prim.to_csv(os.path.join(RESULTS, "testset_primary.csv"), index=False)

show = prim[prim.sensor_config.isin(["la", "ra+rl", "ra+rl+la", "ra+rl+ll+la"])]
cols = ["model", "sensor_config", "primary_mean_f1", "primary_pooled_f1",
        "f1_sbj_18", "f1_sbj_19", "all6_registered_f1"]
print(prim[cols].round(4).to_string(index=False))
print("\nwritten:", os.path.join(RESULTS, "testset_by_subject.csv"), "and",
      os.path.join(RESULTS, "testset_primary.csv"))
