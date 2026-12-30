"""Diminishing-returns figure + LaTeX rows for Table 2 (additive activation steps).

Reads results/paired_additive.csv (from scripts/paired_additive.py) and produces:
  - results/figures_pub/diminishing_returns.{pdf,png}
  - printed LaTeX tabular rows for the manuscript's paired table
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from harpipe.figstyle import PASTEL, apply_style, color, edge, save, style_ax

apply_style()

RESULTS = os.environ.get("HARPIPE_RESULTS", "results")
OUT = os.path.join(RESULTS, "figures_pub")
os.makedirs(OUT, exist_ok=True)

MODEL_ORDER = ["cnn", "lstm", "transformer", "whar:DEEPCONV_LSTM",
               "whar:LITEWAY", "whar:TINIERHAR", "whar:TINYHAR"]
STEP_ORDER = ["1->2", "2->3", "3->4"]
STEP_LABEL = {"1->2": "ra $\\to$ ra+rl", "2->3": "ra+rl $\\to$ ra+rl+la",
              "3->4": "ra+rl+la $\\to$ all four"}


def short_model(m):
    return m.split(":")[-1].lower()


def stars(p):
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


df = pd.read_csv(os.path.join(RESULTS, "paired_additive.csv"))

# ---------------- LaTeX rows for the manuscript table ----------------
print("% LaTeX rows (model & 1->2 & 2->3 & 3->4):")
for m in MODEL_ORDER:
    cells = []
    for step in STEP_ORDER:
        r = df[(df.model == m) & (df.step == step)]
        if len(r) == 0:
            cells.append("--")
        else:
            r = r.iloc[0]
            cells.append(f"${r.gain_mean:+.3f}$^{{{stars(r.wilcoxon_p)}}} ({int(r.wins)}/{int(r.n)})")
    print(f"{short_model(m)} & " + " & ".join(cells) + "\\\\")

# ---------------- figure ----------------
means_per_step = [df[df.step == s].gain_mean.mean() for s in STEP_ORDER]
fig, ax = plt.subplots(figsize=(11.5, 4.8))
xs = np.arange(len(STEP_ORDER))
n_models = len(MODEL_ORDER)
w = 0.8 / n_models
for si, step in enumerate(STEP_ORDER):
    sub = df[df.step == step]
    for mi, m in enumerate(MODEL_ORDER):
        r = sub[sub.model == m]
        if len(r) == 0:
            continue
        r = r.iloc[0]
        x = xs[si] + (mi - (n_models - 1) / 2) * w
        ax.bar(x, r.gain_mean, width=w * 0.92, color=color(mi), edgecolor=edge(mi), linewidth=0.8)
        if r.wilcoxon_p < 0.05:
            ax.text(x, r.gain_mean + 0.006, stars(r.wilcoxon_p), ha="center", va="bottom",
                    fontsize=7, color="#272727")
# cross-model mean per step
ax.plot(xs, means_per_step, color="#272727", lw=1.4, marker="D", ms=5, zorder=5,
        label="mean over models")
ax.axhline(0, color="#272727", lw=0.8)
ax.set_xticks(xs)
ax.set_xticklabels([f"{STEP_LABEL[s]}\nmean {m:+.3f}" for s, m in zip(STEP_ORDER, means_per_step)],
                   fontsize=9.5)
ax.set_ylabel("paired macro-F1 gain per LOSO split")
ax.set_title("Diminishing returns per activation step (clean runs; steps involving the left leg exclude fold loso_10)",
             fontsize=11)
ax.set_ylim(min(0.0, df.gain_mean.min()) - 0.025, df.gain_mean.max() + 0.035)
handles = [plt.Rectangle((0, 0), 1, 1, fc=color(mi), ec=edge(mi)) for mi in range(n_models)]
labels = [short_model(m) for m in MODEL_ORDER]
leg1 = ax.legend(handles, labels, fontsize=8, ncol=7, loc="upper center",
                 bbox_to_anchor=(0.5, -0.18), frameon=False, title="model", title_fontsize=8)
ax.add_artist(leg1)
ax.legend(fontsize=8, loc="upper right", frameon=False)
style_ax(ax)
fig.tight_layout(pad=2)
save(fig, os.path.join(OUT, "diminishing_returns"))
print("\nfigure written to", os.path.join(OUT, "diminishing_returns"))
