"""Prototype: does 2-sensor predictive entropy predict the benefit of adding a 3rd?

Supervisor idea (feedback point 8): based on prediction entropy from two
sensors (ra+rl), predict whether activating a third (la) improves the result.

Zero-GPU design: every run dir stores predictions.npz (logits, y_true,
subjects, fault_hit), so both configurations' per-window outputs are already
on disk. For each model x LOSO fold we pair the ra+rl and ra+rl+la runs
(alignment verified via identical y_true/subjects arrays) and compute:
  - ent2      : per-window predictive entropy of the ra+rl model
  - benefit   : p_true(ra+rl+la) - p_true(ra+rl)   (soft, continuous)
                correct(ra+rl+la) - correct(ra+rl) (hard, in {-1,0,1})

Analyses:
  A. Window-level (descriptive only - windows overlap 4x at 1s stride/4s window):
     benefit by entropy decile (deciles computed within fold, then averaged).
  B. Fold-level (valid inference, n=18): Spearman(mean ent2, fold macro-F1 gain);
     paired Wilcoxon of (high-entropy-quartile benefit - low-quartile benefit).

Outputs:
  results/entropy_benefit_folds.csv     per model x fold
  results/entropy_benefit_summary.csv   per model
  results/figures_pub/entropy_benefit.{pdf,png}
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from harpipe.figstyle import apply_style, color, edge, save, style_ax
from harpipe.metrics import softmax

apply_style()

RESULTS = os.environ.get("HARPIPE_RESULTS", "results")
OUT = os.path.join(RESULTS, "figures_pub")
os.makedirs(OUT, exist_ok=True)

CFG2, CFG3 = "ra+rl", "ra+rl+la"


def per_window_entropy(logits):
    probs = softmax(logits)
    return -(probs * np.log(probs + 1e-12)).sum(axis=1), probs


# ---------------------------------------------------------------- load + dedupe runs
df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df = df[df.get("epochs", 50) != 3]
df["fault"] = df["fault"].fillna("clean")
df = df[(df.fault == "clean") & (df.rate_hz == 50) & (df.model != "moment")
        & (df.sensor_config.isin([CFG2, CFG3]))]
# deterministic re-runs exist (identical val F1); keep one run per cell
df = df.sort_values("run_id").drop_duplicates(["model", "sensor_config", "split"], keep="first")

fold_rows = []
skipped = []
for (model, split), g in df.groupby(["model", "split"]):
    r2 = g[g.sensor_config == CFG2]
    r3 = g[g.sensor_config == CFG3]
    if len(r2) == 0 or len(r3) == 0:
        skipped.append((model, split, "missing config"))
        continue
    r2, r3 = r2.iloc[0], r3.iloc[0]
    p2 = os.path.join(RESULTS, "runs", r2.run_id, "predictions.npz")
    p3 = os.path.join(RESULTS, "runs", r3.run_id, "predictions.npz")
    if not (os.path.exists(p2) and os.path.exists(p3)):
        skipped.append((model, split, "missing npz"))
        continue
    z2, z3 = np.load(p2), np.load(p3)
    if not (np.array_equal(z2["y_true"], z3["y_true"]) and np.array_equal(z2["subjects"], z3["subjects"])):
        skipped.append((model, split, "window misalignment"))
        continue
    y = z2["y_true"]
    ent2, probs2 = per_window_entropy(z2["logits"])
    _, probs3 = per_window_entropy(z3["logits"])
    idx = np.arange(len(y))
    p_true2, p_true3 = probs2[idx, y], probs3[idx, y]
    benefit_soft = p_true3 - p_true2
    benefit_hard = (probs3.argmax(1) == y).astype(float) - (probs2.argmax(1) == y).astype(float)

    # within-fold entropy quartiles
    q_lo, q_hi = np.quantile(ent2, [0.25, 0.75])
    lo, hi = ent2 <= q_lo, ent2 >= q_hi
    # window-level spearman (descriptive)
    rho_w = float(sps.spearmanr(ent2, benefit_soft).statistic)
    fold_rows.append({
        "model": model, "split": split, "n_windows": len(y),
        "mean_ent2": float(ent2.mean()),
        "fold_gain_f1": float(r3.test_macro_f1 - r2.test_macro_f1),
        "benefit_soft_overall": float(benefit_soft.mean()),
        "benefit_hard_overall": float(benefit_hard.mean()),
        "benefit_soft_lowQ": float(benefit_soft[lo].mean()),
        "benefit_soft_highQ": float(benefit_soft[hi].mean()),
        "delta_high_low": float(benefit_soft[hi].mean() - benefit_soft[lo].mean()),
        "hard_rate_lowQ": float(benefit_hard[lo].mean()),
        "hard_rate_highQ": float(benefit_hard[hi].mean()),
        "spearman_window": rho_w,
        "_ent2": ent2, "_benefit": benefit_soft,  # kept for decile figure
    })

folds = pd.DataFrame(fold_rows)
print(f"paired folds: {len(folds)}; skipped: {len(skipped)}")
for s in skipped[:10]:
    print("  skip:", s)

# ---------------------------------------------------------------- per-model summary
sum_rows = []
for model, g in folds.groupby("model"):
    rho_f, p_f = sps.spearmanr(g.mean_ent2, g.fold_gain_f1)
    d = g.delta_high_low
    try:
        w_p = float(sps.wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    except ValueError:
        w_p = float("nan")
    sum_rows.append({
        "model": model, "n_folds": len(g),
        "spearman_fold_rho": float(rho_f), "spearman_fold_p": float(p_f),
        "mean_delta_high_low": float(d.mean()),
        "wilcoxon_high_low_p": w_p,
        "folds_delta_positive": int((d > 0).sum()),
        "mean_spearman_window": float(g.spearman_window.mean()),
        "folds_window_rho_positive": int((g.spearman_window > 0).sum()),
        "mean_benefit_soft": float(g.benefit_soft_overall.mean()),
        "mean_fold_gain": float(g.fold_gain_f1.mean()),
    })
summ = pd.DataFrame(sum_rows)
folds.drop(columns=["_ent2", "_benefit"]).to_csv(os.path.join(RESULTS, "entropy_benefit_folds.csv"), index=False)
summ.to_csv(os.path.join(RESULTS, "entropy_benefit_summary.csv"), index=False)
print("\n== per-model summary ==")
print(summ.round(4).to_string(index=False))

# ---------------------------------------------------------------- decile curves (within fold, then averaged)
decile_rows = []
for row in fold_rows:
    ent, ben = row["_ent2"], row["_benefit"]
    qs = np.quantile(ent, np.linspace(0, 1, 11))
    for i in range(10):
        m = (ent >= qs[i]) & (ent <= qs[i + 1] if i == 9 else ent < qs[i + 1])
        if m.sum() > 0:
            decile_rows.append({"model": row["model"], "decile": i + 1,
                                "mean_ent": float(ent[m].mean()),
                                "mean_benefit": float(ben[m].mean())})
dec = pd.DataFrame(decile_rows)
dec_avg = dec.groupby(["model", "decile"], as_index=False).agg(
    mean_ent=("mean_ent", "mean"), mean_benefit=("mean_benefit", "mean"),
    se=("mean_benefit", lambda s: float(s.std() / np.sqrt(len(s)))))

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for i, (model, g) in enumerate(dec_avg.groupby("model")):
    ax.errorbar(g.decile, g.mean_benefit, yerr=g.se, marker="o", ms=3, lw=1.4,
                color=color(i), markeredgecolor=edge(i), label=model.split(":")[-1].lower())
ax.axhline(0, color="#272727", lw=0.8)
ax.set_xlabel("entropy decile of the ra+rl model (within fold)")
ax.set_ylabel("mean benefit of adding la\n(p_true gain per window)")
ax.set_title("A. Window-level: benefit vs 2-sensor entropy")
ax.legend(fontsize=7, ncol=2)
style_ax(ax)

ax = axes[1]
for i, row in enumerate(summ.itertuples()):
    star = "***" if row.spearman_fold_p < 0.01 else "**" if row.spearman_fold_p < 0.05 else "*" if row.spearman_fold_p < 0.1 else ""
    ax.bar(i, row.spearman_fold_rho, color=color(i), edgecolor=edge(i), linewidth=1.0)
    ax.text(i, row.spearman_fold_rho + (0.02 if row.spearman_fold_rho >= 0 else -0.05),
            f"{row.spearman_fold_rho:.2f}{star}", ha="center", fontsize=8, color="#272727")
ax.axhline(0, color="#272727", lw=0.8)
ax.set_ylim(min(0.0, float(summ.spearman_fold_rho.min())) - 0.08,
            max(0.55, float(summ.spearman_fold_rho.max()) + 0.08))
ax.set_xticks(range(len(summ)))
ax.set_xticklabels([m.split(":")[-1].lower() for m in summ.model], rotation=25, ha="right", fontsize=8)
ax.set_ylabel("Spearman rho (fold level, n=18)")
ax.set_title("B. Fold-level: mean entropy vs F1 gain of adding la")
style_ax(ax)
fig.tight_layout(pad=2)
save(fig, os.path.join(OUT, "entropy_benefit"))
print("\nfigure written to", OUT)
print("\nNOTE: window-level stats are descriptive (4x-overlapping windows);")
print("valid inference is fold-level (n=18 per model).")
