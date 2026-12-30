import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
RESULTS = os.environ.get("HARPIPE_RESULTS", "results")

df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df["fault"] = df["fault"].fillna("clean")
df = df[(df.get("epochs", 50) != 3) & (df.rate_hz == 50) & (df.fault != "clean")]


def entropy_of(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(axis=1), p.max(axis=1), p


def ece(y, p, n_bins=10):
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(float)
    e = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        m = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        if m.sum():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


rows = []
for _, r in df.iterrows():
    p = os.path.join(RESULTS, "runs", r.run_id, "predictions.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p)
    if "fault_hit" not in z or not z["fault_hit"].any():
        continue
    ent, conf, probs = entropy_of(z["logits"])
    hit = z["fault_hit"].astype(bool)
    rows.append({
        "model": r.model, "sensor_config": r.sensor_config, "fault": r.fault, "split": r.split,
        "auroc_entropy": roc_auc_score(hit, ent),
        "auroc_negconf": roc_auc_score(hit, -conf),
        "ece_faulted": ece(z["y_true"][hit], probs[hit]),
        "ece_cleanwin": ece(z["y_true"][~hit], probs[~hit]),
        "ent_faulted": float(ent[hit].mean()), "ent_cleanwin": float(ent[~hit].mean()),
        "frac_faulted": float(hit.mean()),
    })

if rows:
    dd = pd.DataFrame(rows)
    out = dd.groupby(["model", "sensor_config", "fault"]).agg(
        auroc_entropy=("auroc_entropy", "mean"), auroc_entropy_std=("auroc_entropy", "std"),
        auroc_negconf=("auroc_negconf", "mean"),
        ece_faulted=("ece_faulted", "mean"), ece_cleanwin=("ece_cleanwin", "mean"),
        ent_faulted=("ent_faulted", "mean"), ent_cleanwin=("ent_cleanwin", "mean"),
        n_splits=("split", "nunique")).reset_index()
    out.to_csv(os.path.join(RESULTS, "fault_detection_deep.csv"), index=False)
    print(out.round(4).to_string(index=False))
    per_split = dd[["model", "fault", "split", "auroc_entropy"]]
    per_split.to_csv(os.path.join(RESULTS, "fault_detection_per_split.csv"), index=False)

    mc = []
    for rid in os.listdir(os.path.join(RESULTS, "runs")):
        cp = os.path.join(RESULTS, "runs", rid, "config.json")
        pp = os.path.join(RESULTS, "runs", rid, "predictions.npz")
        if not (os.path.exists(cp) and os.path.exists(pp)):
            continue
        cfg = json.load(open(cp))
        if not (cfg.get("train", {}).get("mc_dropout")):
            continue
        if (cfg.get("data", {}).get("faults")):
            continue
        z = np.load(pp)
        ent, conf, probs = entropy_of(z["logits"])
        mc.append({"model": cfg["train"]["model"], "sensor_config": cfg["data"]["sensor_config"],
                   "split": cfg.get("split_name", "?"), "ece_mc": ece(z["y_true"], probs),
                   "ent_mc": float(ent.mean())})
    if mc:
        mdf = pd.DataFrame(mc)
        clean = pd.read_csv(os.path.join(RESULTS, "summary.csv"))
        clean = clean[(clean.get("epochs", 50) != 3) & (clean.fault.fillna("clean") == "clean")]
        agg = clean.groupby(["model", "sensor_config", "split"]).agg(ece=("test_ece", "mean"), ent=("test_entropy", "mean")).reset_index()
        m = mdf.merge(agg, on=["model", "sensor_config", "split"])
        m["ece_gain"] = m.ece - m.ece_mc
        m["ent_delta"] = m.ent - m.ent_mc
        print(m.groupby(["model", "sensor_config"])[["ece", "ece_mc", "ece_gain", "ent", "ent_mc", "ent_delta"]].mean().round(4).to_string())
        m.to_csv(os.path.join(RESULTS, "mc_dropout_vs_plain.csv"), index=False)
else:
    print("no faulted runs with masks yet")
