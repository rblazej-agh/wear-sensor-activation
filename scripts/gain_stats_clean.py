"""Clean paired gain statistics from results/summary.csv.

Computes:
  - Expected gain of each sensor configuration vs the model's best single
    sensor, as a plain paired per-LOSO-split macro-F1 difference against an
    explicit, stated baseline, computed only from clean runs and canonical
    configs.
  - Statistical analysis: Wilcoxon signed-rank + paired t-test +
    bootstrap 95% CI + per-split win rates for the key comparisons.
  - Location interactions: marginal gain of adding a location conditioned
    on the active base set (e.g. la as 2nd vs 4th sensor).

Outputs (results/):
  expected_gain_clean.csv     gain of each config vs the model's best single sensor
  paired_stats.csv            key comparisons with tests, CIs, win rates
  location_interaction.csv    per-location gain conditioned on base set
  marginal_gain_clean.csv    average marginal contribution per location
Figures (results/figures_pub/): expected_gain_paired, marginal_gain_by_location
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
from harpipe.figstyle import (PASTEL, apply_style, bar_labels, color, edge,
                              save, style_ax)

apply_style()

RESULTS = os.environ.get("HARPIPE_RESULTS", "results")
OUT = os.path.join(RESULTS, "figures_pub")
os.makedirs(OUT, exist_ok=True)

LOCS = ["ra", "rl", "ll", "la"]
ALL_CONFIGS = ["+".join(c) for r in range(1, 5) for c in combinations(LOCS, r)]
SINGLES = LOCS
RNG = np.random.default_rng(0)
N_BOOT = 10000


def canon(name):
    """Canonical config name from a string or an iterable of locations."""
    if isinstance(name, str):
        name = name.split("+")
    return "+".join(l for l in LOCS if l in set(name))


def load_clean():
    df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
    df = df[df.get("epochs", 50) != 3]
    df["fault"] = df["fault"].fillna("clean")
    num = ["test_macro_f1"]
    df = df.groupby(["model", "sensor_config", "rate_hz", "split", "seed", "fault"],
                    as_index=False)[num].mean()
    df = df[(df.fault == "clean") & (df.rate_hz == 50)]
    df = df[df.sensor_config.isin(ALL_CONFIGS)]
    # MOMENT runs use 10s/5s windows (vs 4s/1s for all small models) and are
    # excluded from these paired comparisons; see the supplement section.
    df = df[df.model != "moment"]
    # one value per (model, config, split): average over seeds
    per_split = df.groupby(["model", "sensor_config", "split"],
                           as_index=False)["test_macro_f1"].mean()
    return per_split


def series(per_split, model, cfg, rate=50):
    s = per_split[(per_split.model == model) & (per_split.sensor_config == cfg)]
    return s.set_index("split")["test_macro_f1"]


def paired_stats(a, b):
    """Stats for the paired difference a - b over common splits."""
    common = a.index.intersection(b.index)
    d = (a[common] - b[common]).astype(float)
    n = len(d)
    if n < 2:
        return None
    wins = int((d > 0).sum())
    try:
        w_p = float(sps.wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    except ValueError:
        w_p = float("nan")
    t_p = float(sps.ttest_rel(a[common], b[common]).pvalue)
    boots = np.array([d.sample(n=len(d), replace=True, random_state=RNG).mean()
                      for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"gain_mean": float(d.mean()), "gain_std": float(d.std()),
            "wins": wins, "n": n, "wilcoxon_p": w_p, "t_p": t_p,
            "ci_lo": float(lo), "ci_hi": float(hi)}


per_split = load_clean()
models = sorted(per_split.model.unique())
print("models:", models)
print("splits per model:", per_split.groupby("model")["split"].nunique().to_dict())

# ---------------------------------------------------------------- task 2: expected gain vs best single
rows = []
baselines = {}
for model in models:
    singles = {c: series(per_split, model, c).mean() for c in SINGLES
               if len(series(per_split, model, c)) > 0}
    if not singles:
        continue
    base = max(singles, key=singles.get)
    baselines[model] = base
    b = series(per_split, model, base)
    for cfg in ALL_CONFIGS:
        if cfg == base:
            continue
        a = series(per_split, model, cfg)
        st = paired_stats(a, b)
        if st is None:
            continue
        rows.append({"model": model, "baseline": base, "config": cfg, **st})
eg = pd.DataFrame(rows)
eg.to_csv(os.path.join(RESULTS, "expected_gain_clean.csv"), index=False)
print("\n== expected gain vs best single (clean) ==")
print(eg[eg.config.isin(["ra+rl", "ra+rl+la", "ra+rl+ll+la"])]
      [["model", "baseline", "config", "gain_mean", "wins", "n", "wilcoxon_p", "ci_lo", "ci_hi"]]
      .round(4).to_string(index=False))

# ---------------------------------------------------------------- task 4A: key comparisons
rows = []
for model in models:
    base = baselines.get(model)
    if base is None:
        continue
    pairs = [(base, "ra+rl"), ("ra+rl", "ra+rl+la"), ("ra+rl+la", "ra+rl+ll+la")]
    for frm, to in pairs:
        a, b = series(per_split, model, to), series(per_split, model, frm)
        if len(a) == 0 or len(b) == 0:
            continue
        st = paired_stats(a, b)
        if st:
            rows.append({"model": model, "from": frm, "to": to, "axis": "config", **st})
    # sampling-rate comparisons at ra+rl+la are handled below (need rate dimension)

# rates: rebuild per-split series including rate_hz
df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df = df[df.get("epochs", 50) != 3]
df["fault"] = df["fault"].fillna("clean")
df = df.groupby(["model", "sensor_config", "rate_hz", "split", "seed", "fault"],
                as_index=False)[["test_macro_f1"]].mean()
df = df[(df.fault == "clean") & (df.sensor_config == "ra+rl+la")]
rate_split = df.groupby(["model", "rate_hz", "split"], as_index=False)["test_macro_f1"].mean()
for model in models:
    for rate in [25, 10]:
        a = rate_split[(rate_split.model == model) & (rate_split.rate_hz == 50)].set_index("split")["test_macro_f1"]
        b = rate_split[(rate_split.model == model) & (rate_split.rate_hz == rate)].set_index("split")["test_macro_f1"]
        if len(a) == 0 or len(b) == 0:
            continue
        st = paired_stats(a, b)  # 50Hz - rate
        if st:
            rows.append({"model": model, "from": f"{rate}Hz", "to": "50Hz", "axis": "rate", **st})

ps = pd.DataFrame(rows)
ps.to_csv(os.path.join(RESULTS, "paired_stats.csv"), index=False)
print("\n== paired stats (clean) ==")
print(ps[["model", "axis", "from", "to", "gain_mean", "wins", "n",
          "wilcoxon_p", "ci_lo", "ci_hi"]].round(4).to_string(index=False))

# ---------------------------------------------------------------- task 7: location interactions
rows = []
for model in models:
    for loc in LOCS:
        others = [l for l in LOCS if l != loc]
        for r in range(1, len(others) + 1):
            for combo in combinations(others, r):
                base = canon(combo)
                with_loc = canon(combo + (loc,))
                a = series(per_split, model, with_loc)
                b = series(per_split, model, base)
                if len(a) == 0 or len(b) == 0:
                    continue
                st = paired_stats(a, b)
                if st:
                    rows.append({"model": model, "location": loc, "base": base,
                                 "n_sensors_base": len(combo), **st})
inter = pd.DataFrame(rows)
inter.to_csv(os.path.join(RESULTS, "location_interaction.csv"), index=False)
print("\n== la interaction (gain of adding la to each base) ==")
print(inter[inter.location == "la"][["model", "base", "gain_mean", "wins", "n", "wilcoxon_p"]]
      .round(4).to_string(index=False))

# ---------------------------------------------------------------- task 2b: clean marginal per location
rows = []
for model in models:
    for loc in LOCS:
        others = [l for l in LOCS if l != loc]
        base_gains = []
        for r in range(1, len(others) + 1):
            for combo in combinations(others, r):
                base = canon(combo)
                a = series(per_split, model, canon(combo + (loc,)))
                b = series(per_split, model, base)
                if len(a) == 0 or len(b) == 0:
                    continue
                st = paired_stats(a, b)
                if st:
                    base_gains.append(st["gain_mean"])
        if base_gains:
            rows.append({"model": model, "location": loc,
                         "marginal_gain": float(np.mean(base_gains)),
                         "n_bases": len(base_gains)})
marg = pd.DataFrame(rows)
marg.to_csv(os.path.join(RESULTS, "marginal_gain_clean.csv"), index=False)
old_path = os.path.join(RESULTS, "marginal_gain_by_location.csv")
if os.path.exists(old_path):
    old = pd.read_csv(old_path)
    cmp = marg.merge(old, on=["model", "location"], suffixes=("_clean", "_old"))
    print("\n== marginal gain: clean vs old definition ==")
    print(cmp[["model", "location", "marginal_gain_clean", "marginal_gain_old"]].round(4).to_string(index=False))

# ---------------------------------------------------------------- figures
def short_model(m):
    return m.split(":")[-1].lower()

# Fig 7: expected gain vs best single (clean)
TARGETS = ["ra+rl", "ra+rl+la", "ra+rl+ll+la"]
models_with = [m for m in models if m in set(eg.model)]
ncols = 3
nrows = int(np.ceil(len(models_with) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.0 * nrows), sharey=True)
axes = np.atleast_1d(axes).ravel()
for ax, model in zip(axes, models_with):
    g = eg[(eg.model == model) & (eg.config.isin(TARGETS))].set_index("config").loc[TARGETS]
    xs = np.arange(3)
    bars = ax.bar(xs, g.gain_mean, yerr=g.gain_std.fillna(0), capsize=3,
                  color=[color(1), color(2), color(6)], edgecolor="#4D4D4D", linewidth=1.0,
                  error_kw=dict(lw=1.0, ecolor="#4D4D4D"))
    ax.axhline(0, color="#272727", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(["ra+rl", "ra+rl+la", "all"], fontsize=8)
    ax.set_title(f"{short_model(model)} (baseline: {baselines[model]})", fontsize=10)
    for x, r in zip(xs, g.itertuples()):
        va = "bottom" if r.gain_mean >= 0 else "top"
        off = 0.02 if r.gain_mean >= 0 else -0.02
        ax.text(x, r.gain_mean + off * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                f"{r.gain_mean:.2f}\n{int(r.wins)}/{int(r.n)}", ha="center", va=va,
                fontsize=7.5, color="#272727")
    style_ax(ax)
for ax in axes[len(models_with):]:
    ax.set_visible(False)
axes[0].set_ylabel("paired macro-F1 gain vs best single sensor")
fig.suptitle("Gain of additional sensors over the best single sensor (paired per LOSO split; label = mean, wins/n)",
             fontsize=11)
fig.tight_layout(pad=2)
save(fig, os.path.join(OUT, "expected_gain_paired"))

# Fig 6: marginal gain per location (clean definition)
piv = marg.pivot(index="model", columns="location", values="marginal_gain")
piv = piv.reindex(columns=LOCS)
fig, ax = plt.subplots(figsize=(8.2, 4.4))
xs = np.arange(len(piv))
w = 0.2
for i, loc in enumerate(LOCS):
    ax.bar(xs + (i - 1.5) * w, piv[loc], width=w, label=loc,
           color=color(i), edgecolor=edge(i), linewidth=1.0)
ax.axhline(0, color="#272727", lw=1)
ax.set_xticks(xs)
ax.set_xticklabels([short_model(m) for m in piv.index], fontsize=8.5, rotation=25, ha="right")
ax.set_ylabel("average marginal macro-F1 gain of adding the location")
ax.legend(fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3))
style_ax(ax)
fig.tight_layout(pad=2)
save(fig, os.path.join(OUT, "marginal_gain_by_location"))

print("\nfigures written to", OUT)
