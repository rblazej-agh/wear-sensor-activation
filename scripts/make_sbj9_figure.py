"""Summary figure: sbj_9 left-leg signal outlier (WEAR).

Four panels:
  A | raw data: per-subject mean left-leg x-acceleration during jogging
     (sbj_9 vs all 17 others)
  B | per-fold impact: cnn macro-F1 per LOSO fold, ra+rl+la (no ll) vs
     ra+rl+ll+la (with ll); fold loso_10 (test = sbj_9) highlighted
  C | impact on the all-four comparison: paired gain (all4 - ra+rl+la) per model,
     full 18 folds vs excluding loso_10
  D | impact on the left-leg comparison: ll marginal gain per model, full vs excl

Outputs: results/figures_pub/sbj9_outlier_summary.{pdf,png}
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "figures_pub")
RAW = os.path.join(os.environ.get("HARPIPE_DATA_ROOT", "/path/to/WEAR"), "raw/inertial/50hz")
os.makedirs(OUT, exist_ok=True)

RED, RED_E = PASTEL["red"], PASTEL["red_edge"]
GRAY, GRAY_E = PASTEL["gray"], PASTEL["gray_edge"]
BLUE, BLUE_E = PASTEL["blue"], PASTEL["blue_edge"]

MODEL_ORDER = ["cnn", "lstm", "transformer", "whar:DEEPCONV_LSTM",
               "whar:LITEWAY", "whar:TINIERHAR", "whar:TINYHAR"]
SHORT = {"cnn": "cnn", "lstm": "lstm", "transformer": "transformer",
         "whar:DEEPCONV_LSTM": "DeepConvLSTM", "whar:LITEWAY": "LITEWAY",
         "whar:TINIERHAR": "TinierHAR", "whar:TINYHAR": "TinyHAR"}

# ---------------------------------------------------------------- panel A data
subj_means = {}
for i in range(18):
    s = f"sbj_{i}"
    df = pd.read_csv(os.path.join(RAW, s + ".csv"),
                     usecols=["left_leg_acc_x", "left_leg_acc_z", "label"])
    jog = df[df.label == "jogging"]
    subj_means[s] = (jog.left_leg_acc_x.mean(), jog.left_leg_acc_z.std())
others = [v[0] for k, v in subj_means.items() if k != "sbj_9"]
lo_o, hi_o = min(others), max(others)
print("panel A: sbj_9 ll x-mean during jogging =", round(subj_means["sbj_9"][0], 3),
      "| others range", round(lo_o, 3), "..", round(hi_o, 3),
      "| sbj_9 ll z-std =", round(subj_means["sbj_9"][1], 3),
      "| others z-std range", round(min(v[1] for k, v in subj_means.items() if k != "sbj_9"), 3),
      "..", round(max(v[1] for k, v in subj_means.items() if k != "sbj_9"), 3))

# ---------------------------------------------------------------- panel B data
df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df = df[df.get("epochs", 50) != 3]
df["fault"] = df["fault"].fillna("clean")
df = df.groupby(["model", "sensor_config", "rate_hz", "split", "seed", "fault"],
                as_index=False)[["test_macro_f1"]].mean()
df = df[(df.fault == "clean") & (df.rate_hz == 50) & (df.model == "cnn")]
per_split = df.groupby(["sensor_config", "split"], as_index=False)["test_macro_f1"].mean()
folds = [f"loso_{i}" for i in range(1, 19)]

# ---------------------------------------------------------------- panels C/D data
ps_full = pd.read_csv(os.path.join(RESULTS, "paired_stats.csv"))
ps_excl = pd.read_csv(os.path.join(RESULTS, "paired_stats_excl_sbj9.csv"))
m_full = pd.read_csv(os.path.join(RESULTS, "marginal_gain_clean.csv"))
m_excl = pd.read_csv(os.path.join(RESULTS, "marginal_gain_clean_excl_sbj9.csv"))

c_full = ps_full[(ps_full.axis == "config") & (ps_full["from"] == "ra+rl+la")
                 & (ps_full.to == "ra+rl+ll+la")].set_index("model")
c_excl = ps_excl[(ps_excl.axis == "config") & (ps_excl["from"] == "ra+rl+la")
                 & (ps_excl.to == "ra+rl+ll+la")].set_index("model")
d_full = m_full[m_full.location == "ll"].set_index("model")
d_excl = m_excl[m_excl.location == "ll"].set_index("model")

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))

# --- panel A
ax = axes[0, 0]
xs = np.arange(18)
vals = [subj_means[f"sbj_{i}"][0] for i in range(18)]
cols = [RED if i == 9 else BLUE for i in range(18)]
edges = [RED_E if i == 9 else BLUE_E for i in range(18)]
ax.bar(xs, vals, color=cols, edgecolor=edges, linewidth=1.0)
ax.axhspan(lo_o, hi_o, color=GRAY, alpha=0.45, zorder=0)
ax.set_ylim(-1.95, 2.35)
ax.text(0, 2.05, f"gray band = range of the other 17 subjects ({lo_o:.2f}..{hi_o:.2f} g)",
        ha="left", va="center", fontsize=8.5, color="#4D4D4D")
ax.annotate("sbj_9: strong outlier\n(mean -1.66 g, z-std 1.04 vs 0.39-0.62)",
            xy=(9, vals[9]), xytext=(9.8, -1.0), fontsize=8.5, color=RED_E,
            arrowprops=dict(arrowstyle="->", color=RED_E, lw=1.2))
ax.axhline(0, color="#272727", lw=0.8)
ax.set_xticks(xs)
ax.set_xticklabels([f"sbj_{i}" for i in range(18)], fontsize=7.5, rotation=45, ha="right")
ax.set_ylabel("mean left-leg x-acceleration (g)")
ax.set_title("A | Raw data: sbj_9 left-leg x-acceleration (jogging windows)", fontsize=11)
style_ax(ax)

# --- panel B
ax = axes[0, 1]
for cfg, c, e, lab in [("ra+rl+la", BLUE, BLUE_E, "ra+rl+la (no left leg)"),
                       ("ra+rl+ll+la", RED, RED_E, "ra+rl+ll+la (with left leg)")]:
    s = per_split[per_split.sensor_config == cfg].set_index("split").reindex(folds)["test_macro_f1"]
    ax.plot(range(1, 19), s.values, "o-", color=e, markerfacecolor=c, ms=5, lw=1.6, label=lab)
ax.axvline(10, color=GRAY_E, ls="--", lw=1.2)
s9 = per_split[(per_split.sensor_config == "ra+rl+ll+la")].set_index("split").reindex(folds)["test_macro_f1"]
ax.annotate(f"loso_10 (test = sbj_9):\nall-four F1 = {s9.iloc[9]:.2f}",
            xy=(10, s9.iloc[9]), xytext=(11.2, 0.28), fontsize=8.5, color=RED_E,
            arrowprops=dict(arrowstyle="->", color=RED_E, lw=1.2))
ax.set_xticks(range(1, 19))
ax.set_xticklabels([str(i) for i in range(1, 19)], fontsize=8)
ax.set_xlabel("LOSO fold (test subject = fold's validation subject)")
ax.set_ylabel("cnn test macro-F1")
ax.set_ylim(0, 1.0)
ax.legend(fontsize=8.5, loc="lower right")
ax.set_title("B | ll-configs score markedly lower only when sbj_9 is the test subject", fontsize=11)
style_ax(ax)

# --- panel C
ax = axes[1, 0]
xs = np.arange(len(MODEL_ORDER))
w = 0.38
gf = [c_full.loc[m, "gain_mean"] for m in MODEL_ORDER]
ge = [c_excl.loc[m, "gain_mean"] for m in MODEL_ORDER]
b1 = ax.bar(xs - w / 2, gf, width=w, color=GRAY, edgecolor=GRAY_E, linewidth=1.0, label="all 18 folds")
b2 = ax.bar(xs + w / 2, ge, width=w, color=BLUE, edgecolor=BLUE_E, linewidth=1.0,
            label="excl. loso_10 (n=17)")
for i, (x, m) in enumerate(zip(xs, MODEL_ORDER)):
    p = c_excl.loc[m, "wilcoxon_p"]
    star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
    if star:
        ax.text(x + w / 2, ge[i] + 0.003, star, ha="center", fontsize=9, color=BLUE_E)
ax.axhline(0, color="#272727", lw=0.8)
ax.set_ylim(-0.068, 0.058)
ax.set_xticks(xs)
ax.set_xticklabels([SHORT[m] for m in MODEL_ORDER], fontsize=8, rotation=20, ha="right")
ax.set_ylabel("paired macro-F1 gain: all four - ra+rl+la")
ax.legend(fontsize=8.5, loc="upper left")
ax.set_title("C | All-four vs ra+rl+la: full 18 folds vs excluding loso_10", fontsize=11)
style_ax(ax)

# --- panel D
ax = axes[1, 1]
gf = [d_full.loc[m, "marginal_gain"] for m in MODEL_ORDER]
ge = [d_excl.loc[m, "marginal_gain"] for m in MODEL_ORDER]
ax.bar(xs - w / 2, gf, width=w, color=GRAY, edgecolor=GRAY_E, linewidth=1.0, label="all 18 folds")
ax.bar(xs + w / 2, ge, width=w, color=BLUE, edgecolor=BLUE_E, linewidth=1.0,
       label="excl. loso_10 (n=17)")
ax.axhline(0, color="#272727", lw=0.8)
ax.set_ylim(-0.075, 0.10)
ax.set_xticks(xs)
ax.set_xticklabels([SHORT[m] for m in MODEL_ORDER], fontsize=8, rotation=20, ha="right")
ax.set_ylabel("left-leg (ll) marginal macro-F1 gain")
ax.legend(fontsize=8.5, loc="upper left")
ax.set_title("D | Left-leg marginal gain: near-zero -> small positive", fontsize=11)
style_ax(ax)

fig.suptitle("sbj_9 left-leg signal outlier (WEAR dataset) — impact of excluding fold loso_10",
             fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.95), pad=2.0, h_pad=2.5, w_pad=2.5)

path = os.path.join(OUT, "sbj9_outlier_summary")
fig.savefig(path + "_email.png", dpi=140, bbox_inches="tight", pad_inches=0.12)
save(fig, path)
print("wrote", path + ".{pdf,png} and", path + "_email.png")
