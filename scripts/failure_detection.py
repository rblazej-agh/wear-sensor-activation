import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RESULTS = os.environ.get("HARPIPE_RESULTS", "results")
OUT = os.path.join(RESULTS, "figures_full")

df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df = df[df.get("epochs", 50) != 3]
df["fault"] = df["fault"].fillna("clean")
df = df[(df.rate_hz == 50) & (df.fault != "clean")]


def entropy_of(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(axis=1), p.max(axis=1)


rows = []
for _, r in df.iterrows():
    p = os.path.join(RESULTS, "runs", r.run_id, "predictions.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p)
    if "fault_hit" not in z or not z["fault_hit"].any():
        continue
    ent, conf = entropy_of(z["logits"])
    hit = z["fault_hit"].astype(bool)
    if hit.sum() == 0 or (~hit).sum() == 0:
        continue
    rows.append({
        "model": r.model, "sensor_config": r.sensor_config, "fault": r.fault, "split": r.split,
        "auroc_entropy": roc_auc_score(hit, ent),
        "auroc_negconf": roc_auc_score(hit, -conf),
        "ent_faulted": float(ent[hit].mean()), "ent_clean": float(ent[~hit].mean()),
    })

if rows:
    fd = pd.DataFrame(rows)
    agg = fd.groupby(["model", "sensor_config", "fault"]).agg(
        auroc_entropy=("auroc_entropy", "mean"), auroc_negconf=("auroc_negconf", "mean"),
        ent_faulted=("ent_faulted", "mean"), ent_clean=("ent_clean", "mean"), n=("split", "nunique")).reset_index()
    print(agg.round(4).to_string(index=False))
    agg.to_csv(os.path.join(RESULTS, "failure_detection.csv"), index=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sub = agg[agg.model == agg.model.iloc[0]]
    x = np.arange(len(sub))
    ax.bar(x - 0.2, sub.auroc_entropy, width=0.4, label="predictive entropy")
    ax.bar(x + 0.2, sub.auroc_negconf, width=0.4, label="1 - confidence")
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sub.fault, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("AUROC of faulted-window detection")
    ax.set_title(f"Can model uncertainty detect sensor failure? ({agg.model.iloc[0]} @ {sub.sensor_config.iloc[0]})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "failure_detection_auroc.png"), dpi=150)
    plt.close(fig)
else:
    print("no faulted runs with fault_hit masks yet - run wear_fault_detect.yaml first")
