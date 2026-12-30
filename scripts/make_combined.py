import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib.pyplot as plt
from harpipe.figstyle import (PASTEL, apply_style, bar_labels, color, edge, hbar_labels,
                              save, set_xlim_hbars, set_ylim_bars, style_ax)

apply_style()

RESULTS = os.environ.get("HARPIPE_RESULTS", "results")
OUT = os.path.join(RESULTS, "figures_pub", "combined")
os.makedirs(OUT, exist_ok=True)

MAIN_CONFIGS = ["la", "ra+rl", "ra+rl+la", "ra+rl+ll+la"]
MAIN_COLORS = [PASTEL["blue"], PASTEL["green"], PASTEL["gold"], PASTEL["gray"]]
MAIN_EDGES = [PASTEL["blue_edge"], PASTEL["green_edge"], PASTEL["gold_edge"], PASTEL["gray_edge"]]
FOOTNOTE = "ra = right wrist/arm, rl = right leg, ll = left leg, la = left arm"


def short_model(m):
    return m.split(":")[-1].lower()


df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df = df[df.get("epochs", 50) != 3]
df["fault"] = df["fault"].fillna("clean")
num = ["test_macro_f1", "test_entropy", "test_ece"]
df = df.groupby(["model", "sensor_config", "rate_hz", "split", "seed", "fault"], as_index=False)[num].mean()
# Fold loso_10 (test subject sbj_9) is a strong outlier for ll-containing
# configurations (see results/audit_report.txt sec. 3); it is excluded from
# their means (n=17 there, n=18 for non-ll configs). See scripts/sbj9_exclusion.py.
EXCL_SPLIT = "loso_10"
_ll = df.sensor_config.str.split("+").apply(lambda p: "ll" in p)
df = df[~(_ll & (df.split == EXCL_SPLIT))]
agg = df[df.fault == "clean"].groupby(["model", "sensor_config", "rate_hz"], as_index=False).agg(
    f1=("test_macro_f1", "mean"), f1_std=("test_macro_f1", "std"),
    ent=("test_entropy", "mean"), n=("split", "nunique"))

MODELS_4 = ["cnn", "transformer", "whar:TINYHAR", "whar:DEEPCONV_LSTM"]


def grid(nrows, ncols, figsize):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
    return fig, axes


fig, axes = grid(2, 2, (13.5, 8.6))
for ax, model in zip(axes, MODELS_4):
    g = agg[(agg.model == model) & (agg.rate_hz == 50)].set_index("sensor_config")
    sel = [c for c in MAIN_CONFIGS if c in g.index]
    xs = np.arange(len(sel))
    bars = ax.bar(xs, g.loc[sel, "f1"], yerr=g.loc[sel, "f1_std"].fillna(0), capsize=3,
                  color=MAIN_COLORS[:len(sel)], edgecolor=MAIN_EDGES[:len(sel)], linewidth=1.0,
                  error_kw=dict(lw=1.0, ecolor="#4D4D4D"))
    ax.set_xticks(xs)
    ax.set_xticklabels(sel, fontsize=8)
    ax.set_title(short_model(model), fontsize=10)
    set_ylim_bars(ax, g.loc[sel, "f1"], g.loc[sel, "f1_std"].fillna(0), ceiling=1.0)
    bar_labels(ax, bars, fmt="{:.2f}", fontsize=7.5)
    style_ax(ax)
axes[0].set_ylabel("test macro-F1")
axes[2].set_ylabel("test macro-F1")
fig.suptitle("Main sensor configurations @ 50 Hz (mean ± std over LOSO splits)", fontsize=13)
fig.text(0.01, 0.005, FOOTNOTE + "   |   ll-containing configs exclude fold loso_10 (left-leg outlier), n=17; others n=18", fontsize=8, color="#7F7F7F")
fig.tight_layout(rect=(0, 0.03, 1, 0.96), pad=2.2, h_pad=2.2, w_pad=2.5)
save(fig, os.path.join(OUT, "grid_main_configs"))

fig, axes = grid(2, 2, (13.5, 9.2))
for ax, model in zip(axes, MODELS_4):
    g = agg[(agg.model == model) & (agg.rate_hz == 50)].set_index("sensor_config")
    ex = g[(g.n >= 1) & (~g.index.isin(["wrist", "armleg", "all"]))].sort_values("f1", ascending=True)
    if len(ex) < 2:
        ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(short_model(model), fontsize=10)
        continue
    cols = [PASTEL["gold"] if c == ex.index[-1] else PASTEL["blue"] for c in ex.index]
    bars = ax.barh(np.arange(len(ex)), ex["f1"], xerr=ex["f1_std"].fillna(0), capsize=2,
                   color=cols, edgecolor="#4D4D4D", linewidth=0.5, height=0.75,
                   error_kw=dict(lw=0.9, ecolor="#4D4D4D"))
    ax.set_yticks(np.arange(len(ex)))
    ax.set_yticklabels(ex.index, fontsize=7)
    ax.set_title(short_model(model) + ("  (gold = best)" if model == MODELS_4[0] else ""), fontsize=10)
    ax.set_xlim(0, float((ex["f1"] + ex["f1_std"].fillna(0)).max()) * 1.16)
    hbar_labels(ax, bars, fmt="{:.2f}", fontsize=6.5)
    style_ax(ax)
axes[0].set_xlabel("test macro-F1")
axes[2].set_xlabel("test macro-F1")
fig.suptitle("Exhaustive sensor-subset ranking @ 50 Hz (mean ± std over LOSO splits)", fontsize=13)
fig.text(0.01, 0.005, FOOTNOTE + "   |   ll-containing configs exclude fold loso_10 (left-leg outlier), n=17; others n=18", fontsize=8, color="#7F7F7F")
fig.tight_layout(rect=(0, 0.03, 1, 0.96), pad=2.0, h_pad=2.4, w_pad=2.2)
save(fig, os.path.join(OUT, "grid_subset_ranking"))

fig, axes = grid(2, 2, (12.5, 9.0))
for ax, model in zip(axes, MODELS_4):
    g = agg[(agg.model == model) & (agg.rate_hz == 50) & (agg.sensor_config.isin(MAIN_CONFIGS))]
    for i, r in enumerate(g.itertuples()):
        ax.scatter(r.ent, r.f1, s=70, color=MAIN_COLORS[i % 4], edgecolor=MAIN_EDGES[i % 4],
                   linewidth=1.1, label=r.sensor_config, zorder=3)
    ax.set_title(short_model(model), fontsize=10)
    ax.set_xlabel("mean predictive entropy", fontsize=9)
    style_ax(ax)
axes[0].set_ylabel("test macro-F1")
axes[2].set_ylabel("test macro-F1")
axes[3].legend(fontsize=8, loc="best")
fig.suptitle("Uncertainty vs recognition performance @ 50 Hz", fontsize=13)
fig.text(0.01, 0.005, FOOTNOTE + "   |   ll-containing configs exclude fold loso_10 (left-leg outlier), n=17; others n=18", fontsize=8, color="#7F7F7F")
fig.tight_layout(rect=(0, 0.02, 1, 0.96), pad=2.0, h_pad=2.2, w_pad=2.5)
save(fig, os.path.join(OUT, "grid_entropy_vs_f1"))

fig, axes = grid(1, 3, (13.5, 4.2))
for ax, model in zip(axes, ["cnn", "transformer", "whar:TINYHAR"]):
    g = agg[(agg.model == model) & (agg.sensor_config == "ra+rl+la") & (agg.rate_hz.isin([10, 25, 50]))].set_index("rate_hz")
    rates = [r for r in [10, 25, 50] if r in g.index]
    g = g.loc[rates]
    bars = ax.bar([f"{r} Hz" for r in rates], g.f1, yerr=g.f1_std.fillna(0), capsize=3,
                  color=[PASTEL["gray"], PASTEL["teal"], PASTEL["blue"]][:len(rates)],
                  edgecolor=[PASTEL["gray_edge"], PASTEL["teal_edge"], PASTEL["blue_edge"]][:len(rates)],
                  linewidth=1.0, error_kw=dict(lw=1.0, ecolor="#4D4D4D"))
    ax.set_title(f"{short_model(model)} @ ra+rl+la", fontsize=10)
    ax.set_ylabel("test macro-F1" if model == "cnn" else "")
    set_ylim_bars(ax, g.f1, g.f1_std.fillna(0), ceiling=1.0)
    bar_labels(ax, bars, fmt="{:.2f}", fontsize=8)
    style_ax(ax)
fig.suptitle("Sampling-rate ablation (18 LOSO splits)", fontsize=13)
fig.tight_layout(rect=(0, 0.02, 1, 0.93), pad=2.0, w_pad=2.5)
save(fig, os.path.join(OUT, "grid_rate_ablation"))

fi = pd.read_csv(os.path.join(RESULTS, "fault_impact.csv"))


def short_fault(f):
    ftype, rest = f.split(":", 1)
    loc = rest.split("@")[0]
    return f"{ftype} ({loc})" if loc else ftype


fig, axes = grid(2, 2, (13.5, 8.6))
for row, model in enumerate(["cnn", "transformer"]):
    sub = fi[(fi.model == model) & (fi.sensor_config == "ra+rl+la")].sort_values("delta_f1")
    y = np.arange(len(sub))
    labels = [short_fault(f) for f in sub.fault]
    b1 = axes[row * 2].barh(y, sub.delta_f1, color=PASTEL["red"], edgecolor=PASTEL["red_edge"], linewidth=1.0, height=0.7)
    axes[row * 2].set_title(f"{short_model(model)}: Δ macro-F1 under fault", fontsize=10)
    axes[row * 2].set_yticks(y)
    axes[row * 2].set_yticklabels(labels, fontsize=8)
    b2 = axes[row * 2 + 1].barh(y, sub.delta_entropy, color=PASTEL["blue"], edgecolor=PASTEL["blue_edge"], linewidth=1.0, height=0.7)
    axes[row * 2 + 1].set_title(f"{short_model(model)}: Δ entropy under fault", fontsize=10)
    axes[row * 2 + 1].set_yticks(y)
    axes[row * 2 + 1].set_yticklabels(labels, fontsize=8)
    for ax, bars in [(axes[row * 2], b1), (axes[row * 2 + 1], b2)]:
        ax.axvline(0, color="#272727", lw=1)
        set_xlim_hbars(ax, [b.get_width() for b in bars], pad=0.3)
        hbar_labels(ax, bars, fmt="{:+.2f}", fontsize=7)
        style_ax(ax)
fig.suptitle("Injected fault impact @ ra+rl+la (18 LOSO splits)", fontsize=13)
fig.tight_layout(rect=(0, 0.02, 1, 0.95), pad=2.0, h_pad=2.4, w_pad=3.0)
save(fig, os.path.join(OUT, "grid_fault_impact"))

fd = pd.read_csv(os.path.join(RESULTS, "failure_detection.csv"))
fd_models = [m for m in ["cnn", "transformer", "whar:TINYHAR"] if m in set(fd.model)]
fig = plt.figure(figsize=(13.5, 8.2))
gs = fig.add_gridspec(2, 4)
slots = [(0, 0, 2), (0, 2, 4), (1, 1, 3)]
for (row, c0, c1), model in zip(slots, fd_models):
    ax = fig.add_subplot(gs[row, c0:c1])
    sub = fd[(fd.model == model) & (fd.sensor_config == "ra+rl+la")].sort_values("auroc_entropy")
    xs = np.arange(len(sub))
    b1 = ax.bar(xs - 0.2, sub.auroc_entropy, width=0.4, label="entropy", color=PASTEL["blue"], edgecolor=PASTEL["blue_edge"], linewidth=1.0)
    b2 = ax.bar(xs + 0.2, sub.auroc_negconf, width=0.4, label="1−confidence", color=PASTEL["green"], edgecolor=PASTEL["green_edge"], linewidth=1.0)
    ax.axhline(0.5, color="#7F7F7F", ls="--", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([short_fault(f) for f in sub.fault], fontsize=8, rotation=20, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_title(f"{short_model(model)} @ ra+rl+la: AUROC of fault detection", fontsize=10)
    ax.set_ylabel("AUROC" if model == "cnn" else "")
    ax.legend(fontsize=8)
    bar_labels(ax, b1, fmt="{:.2f}", fontsize=7)
    bar_labels(ax, b2, fmt="{:.2f}", fontsize=7)
    style_ax(ax)
fig.suptitle("Can model uncertainty detect sensor failure?", fontsize=13)
fig.tight_layout(rect=(0, 0.02, 1, 0.93), pad=2.0, w_pad=2.5)
save(fig, os.path.join(OUT, "grid_failure_detection"))

# The failure-aware activation figure is generated by scripts/failure_aware_eg_v2.py
# (results/figures_pub/failure_aware_activation) and the marginal-gain figure by
# scripts/sbj9_exclusion.py (results/figures_pub/marginal_gain_by_location_excl_sbj9);
# the legacy CSVs those older blocks read now live in results/_legacy/.

gains = pd.read_csv(os.path.join(RESULTS, "expected_gain_clean_excl_sbj9.csv"))  # excl. sbj_9 fold for ll-configs
gains = gains[gains.config.isin(["ra+rl", "ra+rl+la", "ra+rl+ll+la"])]
models = sorted(gains.model.unique())
ncols = 3
nrows = int(np.ceil(len(models) / ncols))
fig = plt.figure(figsize=(3.6 * ncols, 3.1 * nrows))
gs = fig.add_gridspec(nrows, ncols)
gmax = (gains.gain_mean + gains.gain_std.fillna(0)).max()
gmin = float(gains.gain_mean.min())
for i, model in enumerate(models):
    row, col = divmod(i, ncols)
    if row == nrows - 1 and len(models) % ncols != 0:
        col = (ncols - len(models) % ncols) // 2 + i % ncols
    ax = fig.add_subplot(gs[row, col])
    g = gains[gains.model == model].set_index("config").loc[["ra+rl", "ra+rl+la", "ra+rl+ll+la"]]
    xs = np.arange(3)
    ax.bar(xs, g.gain_mean, yerr=g.gain_std.fillna(0), capsize=3,
           color=MAIN_COLORS[1:], edgecolor=MAIN_EDGES[1:], linewidth=1.0,
           error_kw=dict(lw=1.0, ecolor="#4D4D4D"))
    ax.axhline(0, color="#272727", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(["ra+rl", "ra+rl+la", "all"], fontsize=8)
    ax.set_title(short_model(model), fontsize=10)
    ax.set_ylim(min(0.0, gmin) - 0.12, gmax * 1.45)
    for x, r in zip(xs, g.itertuples()):
        if r.gain_mean >= 0:
            ax.text(x, r.gain_mean + 0.02 * gmax, f"{r.gain_mean:.2f}\n{int(r.wins)}/{int(r.n)}", ha="center", va="bottom", fontsize=7.5, color="#272727")
        else:
            ax.text(x, r.gain_mean - 0.03 * gmax, f"{r.gain_mean:.2f}\n{int(r.wins)}/{int(r.n)}", ha="center", va="top", fontsize=7.5, color="#272727")
    style_ax(ax)
fig.supylabel("paired macro-F1 gain vs each model's best single sensor", fontsize=11)
fig.suptitle("Expected recognition gain of additional sensors (per LOSO split; label = mean, wins/n)", fontsize=12)
fig.text(0.01, -0.02, FOOTNOTE + "   |   ll-containing configs exclude fold loso_10 (left-leg outlier), n=17; TinyHAR baseline = ll under this rule", fontsize=8, color="#7F7F7F")
fig.tight_layout(rect=(0.04, 0.03, 1, 0.94), pad=2.0, h_pad=3.0, w_pad=2.5)
save(fig, os.path.join(OUT, "expected_gain_paired"))

print("combined figures:", sorted(os.listdir(OUT)))
