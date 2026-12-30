"""Generalized entropy->benefit analysis across cardinalities.

Extends entropy_benefit_prototype.py: instead of only ra+rl -> ra+rl+la,
pair EVERY valid (base, base+location) addition and group by cardinality
transition (1->2, 2->3, 3->4). Question: is the "high entropy of the smaller
config predicts benefit of adding a sensor" effect specific to 2->3, or
general?

Zero GPU: all pairs use stored predictions.npz (alignment verified per pair
via identical y_true/subjects). Statistics per pair-fold as in the prototype;
aggregated per transition x model (fold-averaged first, then across folds,
so multiple pairs within a fold do not inflate n).

Outputs:
  results/entropy_benefit_general_folds.csv    pair-fold level
  results/entropy_benefit_general_summary.csv  transition x model level
  results/figures_pub/entropy_benefit_general.{pdf,png}
"""
import os
import sys
from itertools import combinations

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

LOCS = ["ra", "rl", "ll", "la"]
CONFIGS = ["+".join(c) for r in range(1, 5) for c in combinations(LOCS, r)]


def add_loc(cfg, loc):
    return "+".join(l for l in LOCS if l in set(cfg.split("+")) | {loc})


PAIRS = []
for cfg in CONFIGS:
    locs = set(cfg.split("+"))
    for loc in LOCS:
        if loc not in locs:
            PAIRS.append((cfg, add_loc(cfg, loc), loc, len(locs)))
print(f"{len(PAIRS)} valid (base, base+loc) pairs")

MAIN = [("la", "rl+la"), ("ra+rl", "ra+rl+la"), ("ra+rl+la", "ra+rl+ll+la")]

# ---------------------------------------------------------------- load runs
df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df = df[df.get("epochs", 50) != 3]
df["fault"] = df["fault"].fillna("clean")
df = df[(df.fault == "clean") & (df.rate_hz == 50) & (df.model != "moment")
        & (df.sensor_config.isin(CONFIGS))]
df = df.sort_values("run_id").drop_duplicates(["model", "sensor_config", "split"], keep="first")

cache = {}
skipped = []


def load_run(model, cfg, split):
    key = (model, cfg, split)
    if key in cache:
        return cache[key]
    r = df[(df.model == model) & (df.sensor_config == cfg) & (df.split == split)]
    if len(r) == 0:
        cache[key] = None
        return None
    r = r.iloc[0]
    p = os.path.join(RESULTS, "runs", r.run_id, "predictions.npz")
    if not os.path.exists(p):
        cache[key] = None
        return None
    z = np.load(p)
    probs = softmax(z["logits"])
    y = z["y_true"]
    ent = -(probs * np.log(probs + 1e-12)).sum(axis=1)
    idx = np.arange(len(y))
    cache[key] = {"ent": ent, "p_true": probs[idx, y],
                  "correct": (probs.argmax(1) == y).astype(float),
                  "y": y, "subjects": z["subjects"], "f1": float(r.test_macro_f1)}
    return cache[key]


rows = []
for (model, split), g in df.groupby(["model", "split"]):
    for base, withloc, loc, n_base in PAIRS:
        a = load_run(model, base, split)
        b = load_run(model, withloc, split)
        if a is None or b is None:
            continue
        if not (np.array_equal(a["y"], b["y"]) and np.array_equal(a["subjects"], b["subjects"])):
            skipped.append((model, split, base, withloc))
            continue
        benefit = b["p_true"] - a["p_true"]
        hard = b["correct"] - a["correct"]
        ent = a["ent"]
        q_lo, q_hi = np.quantile(ent, [0.25, 0.75])
        lo, hi = ent <= q_lo, ent >= q_hi
        qs = np.quantile(ent, np.linspace(0, 1, 11))
        dec = []
        for i in range(10):
            m = (ent >= qs[i]) & ((ent < qs[i + 1]) if i < 9 else (ent <= qs[i + 1]))
            dec.append(float(benefit[m].mean()) if m.sum() else np.nan)
        rows.append({
            "model": model, "split": split, "base": base, "added": loc,
            "with_cfg": withloc, "transition": f"{n_base}->{n_base + 1}",
            "n_windows": len(ent), "mean_ent": float(ent.mean()),
            "fold_gain_f1": b["f1"] - a["f1"],
            "benefit_soft_overall": float(benefit.mean()),
            "benefit_hard_overall": float(hard.mean()),
            "delta_high_low": float(benefit[hi].mean() - benefit[lo].mean()),
            "hard_lowQ": float(hard[lo].mean()), "hard_highQ": float(hard[hi].mean()),
            "spearman_window": float(sps.spearmanr(ent, benefit).statistic),
            **{f"dec{i+1}": dec[i] for i in range(10)},
        })

folds = pd.DataFrame(rows)
folds.to_csv(os.path.join(RESULTS, "entropy_benefit_general_folds.csv"), index=False)
print(f"pair-folds computed: {len(folds)}; skipped (misaligned): {len(skipped)}")
print("coverage by transition:", folds.groupby("transition").size().to_dict())

# ---------------------------------------------------------------- summary: transition x model
sum_rows = []
for (tr, model), g in folds.groupby(["transition", "model"]):
    # fold-averaged first (multiple pairs per fold must not inflate n)
    per_fold = g.groupby("split").agg(
        delta=("delta_high_low", "mean"), rho_w=("spearman_window", "mean"),
        mean_ent=("mean_ent", "mean"), gain=("fold_gain_f1", "mean"),
        hard_lo=("hard_lowQ", "mean"), hard_hi=("hard_highQ", "mean"))
    d = per_fold.delta
    try:
        w_p = float(sps.wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    except ValueError:
        w_p = float("nan")
    rho_f, p_f = sps.spearmanr(per_fold.mean_ent, per_fold.gain)
    sum_rows.append({
        "transition": tr, "model": model, "n_folds": len(per_fold),
        "n_pairs": g.groupby("split").size().mean(),
        "mean_rho_window": float(per_fold.rho_w.mean()),
        "folds_rho_positive": int((per_fold.rho_w > 0).sum()),
        "mean_delta_high_low": float(d.mean()),
        "wilcoxon_p": w_p, "folds_delta_positive": int((d > 0).sum()),
        "spearman_fold_rho": float(rho_f), "spearman_fold_p": float(p_f),
        "hard_lowQ": float(per_fold.hard_lo.mean()), "hard_highQ": float(per_fold.hard_hi.mean()),
        "mean_gain": float(per_fold.gain.mean()),
    })
summ = pd.DataFrame(sum_rows)
summ.to_csv(os.path.join(RESULTS, "entropy_benefit_general_summary.csv"), index=False)

print("\n== transition x model ==")
print(summ[["transition", "model", "mean_rho_window", "folds_rho_positive",
            "mean_delta_high_low", "wilcoxon_p", "folds_delta_positive",
            "spearman_fold_rho", "hard_lowQ", "hard_highQ", "mean_gain"]]
      .round(4).to_string(index=False))

print("\n== transition-level (averaged over models) ==")
tr_agg = summ.groupby("transition").agg(
    mean_rho_window=("mean_rho_window", "mean"),
    mean_delta=("mean_delta_high_low", "mean"),
    mean_fold_rho=("spearman_fold_rho", "mean"),
    mean_gain=("mean_gain", "mean"),
    hard_lowQ=("hard_lowQ", "mean"), hard_highQ=("hard_highQ", "mean"))
print(tr_agg.round(4).to_string())

print("\n== MAIN transitions per model ==")
for base, withloc in MAIN:
    sub = folds[(folds.base == base) & (folds.with_cfg == withloc)]
    if len(sub) == 0:
        print(f"{base} -> {withloc}: no data")
        continue
    per_fold = sub.groupby(["model", "split"]).agg(
        delta=("delta_high_low", "mean"), rho_w=("spearman_window", "mean"))
    print(f"\n{base} -> {withloc}:")
    print(per_fold.groupby("model").agg(
        rho_w=("rho_w", "mean"), delta=("delta", "mean"),
        folds_pos=("delta", lambda s: int((s > 0).sum()))).round(4).to_string())

# ---------------------------------------------------------------- figure
dec_cols = [f"dec{i}" for i in range(1, 11)]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for i, (tr, g) in enumerate(folds.groupby("transition")):
    # average decile curves over pair-folds, SE across folds
    per_fold_dec = g.groupby("split")[dec_cols].mean()
    mean = per_fold_dec.mean()
    se = per_fold_dec.std() / np.sqrt(len(per_fold_dec))
    xs = np.arange(1, 11)
    ax.errorbar(xs, mean.values, yerr=se.values, marker="o", ms=3, lw=1.6,
                color=color(i), markeredgecolor=edge(i), label=f"{tr} sensors")
ax.axhline(0, color="#272727", lw=0.8)
ax.set_xlabel("entropy decile of the smaller config (within fold)")
ax.set_ylabel("mean benefit of adding a sensor\n(p_true gain per window)")
ax.set_title("A. Benefit vs entropy, by cardinality transition")
ax.legend(fontsize=8)
style_ax(ax)

ax = axes[1]
trs = sorted(summ.transition.unique())
xs = np.arange(len(trs))
w = 0.35
win_rho = [summ[summ.transition == t].mean_rho_window.mean() for t in trs]
fold_rho = [summ[summ.transition == t].spearman_fold_rho.mean() for t in trs]
ax.bar(xs - w / 2, win_rho, width=w, color=color(0),
       edgecolor=edge(0), label="window-level rho (mean over models)")
ax.bar(xs + w / 2, fold_rho, width=w, color=color(1), edgecolor=edge(1),
       label="fold-level rho (mean over models)")
for x, v in zip(xs - w / 2, win_rho):
    ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
for x, v in zip(xs + w / 2, fold_rho):
    ax.text(x, v + (0.02 if v >= 0 else -0.05), f"{v:.2f}", ha="center", fontsize=8)
ax.axhline(0, color="#272727", lw=0.8)
ax.set_ylim(min(0.0, min(win_rho + fold_rho)) - 0.08,
            max(0.45, max(win_rho + fold_rho) + 0.08))
ax.set_xticks(xs)
ax.set_xticklabels([f"{t} sensors" for t in trs])
ax.set_ylabel("Spearman rho (entropy vs benefit)")
ax.set_title("B. Effect strength by transition")
ax.legend(fontsize=8)
style_ax(ax)
fig.tight_layout(pad=2)
save(fig, os.path.join(OUT, "entropy_benefit_general"))
print("\nfigure written to", OUT)
