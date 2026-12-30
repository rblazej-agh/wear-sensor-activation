#!/usr/bin/env python3
"""Analyze MOMENT foundation models vs small models (LOSO) and fewshot learning curves.

Outputs:
  results/moment_vs_small.csv       mean+/-std over 18 LOSO folds per model x sensor_config
  results_fewshot/fewshot_curves.csv  test macro F1 vs k per model x sensor_config
  results_fewshot/fewshot_fullref.csv  clean testset (train-17) reference points

Replicate runs (same model/config/split, distinct run_ids, e.g. after WSL
restarts) are averaged within fold before computing fold statistics.
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "results")
FEWSHOT = os.path.join(ROOT, "results_fewshot")
TESTSET = os.path.join(ROOT, "results_testset")

SENSOR_CONFIGS = ["ra", "ra+rl", "ra+rl+la"]
SMALL_MODELS = ["cnn", "transformer", "lstm", "whar:TINYHAR", "whar:TINIERHAR",
                "whar:DEEPCONV_LSTM", "whar:LITEWAY"]
METRICS = ["test_macro_f1", "test_accuracy", "test_ece", "test_entropy"]


def load_loso_clean():
    df = pd.read_csv(os.path.join(RESULTS, "summary.csv"))
    df = df[(df.fault == "clean") & (df.rate_hz == 50)
            & (df.split.str.startswith("loso"))
            & (df.sensor_config.isin(SENSOR_CONFIGS))]
    return df


def add_moment_size(df):
    """Map moment run_ids to their HF model size via per-run config.json."""
    sizes = {}
    for rid in df.loc[df.model == "moment", "run_id"].unique():
        cfg = json.load(open(os.path.join(RESULTS, "runs", rid, "config.json")))
        name = cfg["train"]["model_kwargs"]["model_name"]
        sizes[rid] = name.split("/")[-1].replace("MOMENT-1-", "moment-")
    df = df.copy()
    df.loc[df.model == "moment", "model"] = df.loc[df.model == "moment", "run_id"].map(sizes)
    # drop smoke runs (epochs < 10)
    df = df[df.epochs >= 10]
    return df


def fold_stats(df):
    """Average replicates within fold, then mean/std across folds."""
    per_fold = (df.groupby(["model", "sensor_config", "split"])[METRICS]
                  .mean().reset_index())
    out = (per_fold.groupby(["model", "sensor_config"])[METRICS]
           .agg(["mean", "std", "count"]).reset_index())
    out.columns = ["_".join(c).rstrip("_") for c in out.columns]
    n = per_fold.groupby(["model", "sensor_config"]).size().rename("n_folds").reset_index()
    out = out.merge(n, on=["model", "sensor_config"])
    return out


def main():
    # --- Part A: MOMENT vs small models, LOSO ---
    df = add_moment_size(load_loso_clean())
    df = df[df.model.isin(SMALL_MODELS + ["moment-small", "moment-base", "moment-large"])]
    stats = fold_stats(df)
    stats.to_csv(os.path.join(RESULTS, "moment_vs_small.csv"), index=False)

    print("=== LOSO (18 folds), clean, 50 Hz: test macro F1 mean +/- std ===")
    piv = stats.pivot(index="model", columns="sensor_config",
                      values="test_macro_f1_mean")
    std = stats.pivot(index="model", columns="sensor_config",
                      values="test_macro_f1_std")
    order = SMALL_MODELS + ["moment-small", "moment-base", "moment-large"]
    for m in order:
        if m not in piv.index:
            continue
        cells = []
        for sc in SENSOR_CONFIGS:
            if sc in piv.columns and pd.notna(piv.loc[m, sc]):
                cells.append(f"{sc}: {piv.loc[m, sc]:.3f} +/- {std.loc[m, sc]:.3f}")
        print(f"  {m:22s} " + " | ".join(cells))

    # --- Part B: fewshot learning curves ---
    fs = pd.read_csv(os.path.join(FEWSHOT, "summary.csv"))
    fs["k"] = fs.split.str.replace("fewshot_k", "").astype(int)
    curves = (fs.groupby(["model", "sensor_config", "k"])[METRICS]
                .mean().reset_index()
                .sort_values(["model", "sensor_config", "k"]))
    curves.to_csv(os.path.join(FEWSHOT, "fewshot_curves.csv"), index=False)

    print("\n=== Fewshot (test s18-s23): test macro F1 vs k ===")
    for (m, sc), g in curves.groupby(["model", "sensor_config"]):
        pts = " ".join(f"k={r.k}:{r.test_macro_f1:.3f}" for r in g.itertuples())
        print(f"  {m:16s} {sc:10s} {pts}")

    # --- Part C: full-data (train-17) testset reference ---
    ts = pd.read_csv(os.path.join(TESTSET, "summary.csv"))
    ts = ts[(ts.fault == "clean") & (ts.sensor_config.isin(SENSOR_CONFIGS))]
    ref = (ts.groupby(["model", "sensor_config"])[METRICS]
             .mean().reset_index())
    ref.to_csv(os.path.join(FEWSHOT, "fewshot_fullref.csv"), index=False)

    print("\n=== Full-data reference (testset split, train 17 / test s18-s23) ===")
    for r in ref.itertuples():
        print(f"  {r.model:16s} {r.sensor_config:10s} F1={r.test_macro_f1:.3f}")


if __name__ == "__main__":
    sys.exit(main())
