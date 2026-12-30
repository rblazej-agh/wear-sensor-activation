import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .figstyle import PASTEL, apply_style, bar_labels, color, edge, save, set_ylim_bars, style_ax

apply_style()

ALIAS = {"wrist": "ra", "leg": "rl", "left_wrist": "la", "left_leg": "ll", "armleg": "ra+rl", "all": "ra+rl+ll+la"}


def canon(c):
    return ALIAS.get(c, c)


def aggregate(df, keys):
    g = df.groupby(keys).agg(
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),
        test_entropy_mean=("test_entropy", "mean"),
        test_ece_mean=("test_ece", "mean"),
        test_nll_mean=("test_nll", "mean"),
        n_splits=("split", "nunique"),
    ).reset_index()
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--exclude-epochs", type=int, default=None)
    args = ap.parse_args()
    summary = os.path.join(args.results, "summary.csv")
    df = pd.read_csv(summary)
    if args.exclude_epochs is not None and "epochs" in df.columns:
        df = df[df["epochs"] != args.exclude_epochs]
    out_dir = args.out or os.path.join(args.results, "figures")
    os.makedirs(out_dir, exist_ok=True)

    agg = aggregate(df, ["model", "sensor_config", "rate_hz"])
    agg.to_csv(os.path.join(args.results, "aggregated.csv"), index=False)
    print(agg.to_string(index=False))

    for i, model in enumerate(agg["model"].unique()):
        sub = agg[agg["model"] == model]
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        x = np.arange(len(sub))
        bars = ax.bar(x, sub["test_macro_f1_mean"], yerr=sub["test_macro_f1_std"].fillna(0), capsize=4,
                      color=color(i), edgecolor=edge(i), linewidth=1.0, error_kw=dict(lw=1.1, ecolor="#4D4D4D"))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{canon(r.sensor_config)}@{int(r.rate_hz)}Hz" for r in sub.itertuples()], rotation=30, ha="right", fontsize=8.5)
        ax.set_ylabel("test macro-F1")
        ax.set_title(f"{model.split(':')[-1].lower()} — sensor config / rate")
        set_ylim_bars(ax, sub["test_macro_f1_mean"], sub["test_macro_f1_std"].fillna(0), ceiling=1.0)
        bar_labels(ax, bars, fmt="{:.2f}", fontsize=8)
        style_ax(ax)
        fig.tight_layout(pad=2)
        save(fig, os.path.join(out_dir, f"f1_by_config_{model.split(':')[-1].lower()}"))

        fig, ax = plt.subplots(figsize=(5.6, 4.4))
        for j, r in enumerate(sub.itertuples()):
            ax.scatter(r.test_entropy_mean, r.test_macro_f1_mean, s=80, color=color(j), edgecolor=edge(j),
                       linewidth=1.1, label=f"{canon(r.sensor_config)}@{int(r.rate_hz)}Hz", zorder=3)
        ax.set_xlabel("mean predictive entropy (uncertainty)")
        ax.set_ylabel("test macro-F1")
        ax.set_title(f"{model.split(':')[-1].lower()} — uncertainty vs performance")
        ax.legend(fontsize=7.5, loc="best")
        style_ax(ax)
        fig.tight_layout(pad=2)
        save(fig, os.path.join(out_dir, f"entropy_vs_f1_{model.split(':')[-1].lower()}"))

    base_cfg = {}
    for model, grp in df.groupby("model"):
        cfgs = set(grp["sensor_config"].unique())
        base_cfg[model] = "ra" if "ra" in cfgs else ("wrist" if "wrist" in cfgs else sorted(cfgs)[0])
    rows = []
    for model, base_sensor in base_cfg.items():
        sub = df[df["model"] == model]
        base = sub[sub["sensor_config"] == base_sensor].groupby("split")["test_macro_f1"].mean()
        for cfg_name, grp in sub.groupby("sensor_config"):
            if cfg_name == base_sensor:
                continue
            per_split = grp.groupby("split")["test_macro_f1"].mean()
            common = base.index.intersection(per_split.index)
            gain = (per_split[common] - base[common]).mean()
            ent_drop = (grp["test_entropy"].mean() - sub[sub["sensor_config"] == base_sensor]["test_entropy"].mean())
            rows.append({"model": model, "baseline": base_sensor, "config": cfg_name, "expected_f1_gain": gain, "entropy_change": ent_drop})
    gains = pd.DataFrame(rows)
    gains.to_csv(os.path.join(args.results, "expected_gain.csv"), index=False)
    if len(gains):
        print(gains.to_string(index=False))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(gains))
        ax.bar(x, gains["expected_f1_gain"])
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.model}\n{r.config} vs {r.baseline}" for r in gains.itertuples()], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("expected macro-F1 gain vs baseline")
        ax.set_title("Expected recognition gain of additional sensors")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "expected_gain.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
