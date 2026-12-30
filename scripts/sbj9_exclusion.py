"""Exclude fold loso_10 (test subject sbj_9) from ll-involving analyses.

Background (results/audit_report.txt sec. 3): sbj_9's left-leg (ll)
accelerometer readings are a strong outlier compared to the other 17
participants (mean x ≈ -1.66 g during jogging vs +1.18..+1.79 g for all
others). Every ll-containing configuration scores markedly lower when
sbj_9 is the TEST subject (fold loso_10, verified via
WEAR/annotations/60fps/wear_split_10.json -> Validation = sbj_9).

Rule applied throughout this script: any per-config mean or paired
comparison in which either side contains ll drops fold loso_10 (n = 17);
statistics over non-ll configurations keep all 18 folds. This is a
robustness choice about which folds enter the statistics, not a
modification of the data. Full-18-fold variants remain in the *_clean.csv
files produced by gain_stats_clean.py.

Outputs (results/):
  sbj9_per_config_means.csv          full-18 vs excl-17 mean/std per config
  expected_gain_clean_excl_sbj9.csv  gain vs best single (exclusion rule)
  paired_stats_excl_sbj9.csv         key comparisons (exclusion rule)
  location_interaction_excl_sbj9.csv per-location gain conditioned on base
  marginal_gain_clean_excl_sbj9.csv  average marginal contribution per location
Figures (results/figures_pub/):
  marginal_gain_by_location_excl_sbj9, expected_gain_paired_excl_sbj9
The marginal-gain figure is restricted to models with a full 15-subset
sweep (cnn, transformer, DeepConvLSTM, TinyHAR) so every bar averages
over the same base configurations; sparse-grid models (lstm, LITEWAY,
TinierHAR) are excluded from that panel only.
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

apply_style()

RESULTS = os.environ.get("HARPIPE_RESULTS", "results")
OUT = os.path.join(RESULTS, "figures_pub")
os.makedirs(OUT, exist_ok=True)

LOCS = ["ra", "rl", "ll", "la"]
ALL_CONFIGS = ["+".join(c) for r in range(1, 5) for c in combinations(LOCS, r)]
SINGLES = LOCS
EXCL_SPLIT = "loso_10"  # test subject sbj_9 (ll signal outlier)
RNG = np.random.default_rng(0)
N_BOOT = 10000


def canon(name):
    if isinstance(name, str):
        name = name.split("+")
    return "+".join(l for l in LOCS if l in set(name))


def has_ll(cfg):
    return "ll" in cfg.split("+")


def load_clean():
    df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
    df = df[df.get("epochs", 50) != 3]
    df["fault"] = df["fault"].fillna("clean")
    df = df.groupby(["model", "sensor_config", "rate_hz", "split", "seed", "fault"],
                    as_index=False)[["test_macro_f1"]].mean()
    df = df[(df.fault == "clean") & (df.rate_hz == 50)]
    df = df[df.sensor_config.isin(ALL_CONFIGS)]
    df = df[df.model != "moment"]
    return df.groupby(["model", "sensor_config", "split"],
                      as_index=False)["test_macro_f1"].mean()


def series(per_split, model, cfg):
    s = per_split[(per_split.model == model) & (per_split.sensor_config == cfg)]
    return s.set_index("split")["test_macro_f1"]


def pair(per_split, model, cfg_a, cfg_b):
    """Paired series; drops EXCL_SPLIT from both sides if either config has ll."""
    a = series(per_split, model, cfg_a)
    b = series(per_split, model, cfg_b)
    if has_ll(cfg_a) or has_ll(cfg_b):
        a = a.drop(index=EXCL_SPLIT, errors="ignore")
        b = b.drop(index=EXCL_SPLIT, errors="ignore")
    return a, b


def paired_stats(a, b):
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

# ------------------------------------------------- per-config means, full vs excl
rows = []
for model in models:
    for cfg in ALL_CONFIGS:
        s = series(per_split, model, cfg)
        if len(s) == 0:
            continue
        s_ex = s.drop(index=EXCL_SPLIT, errors="ignore") if has_ll(cfg) else s
        rows.append({"model": model, "config": cfg, "has_ll": has_ll(cfg),
                     "mean_full": s.mean(), "std_full": s.std(), "n_full": len(s),
                     "mean_excl": s_ex.mean(), "std_excl": s_ex.std(), "n_excl": len(s_ex)})
pcm = pd.DataFrame(rows)
pcm.to_csv(os.path.join(RESULTS, "sbj9_per_config_means.csv"), index=False)

# ------------------------------------------------- baselines (best single) full vs excl
baselines_full, baselines_excl = {}, {}
for model in models:
    for store, excl in ((baselines_full, False), (baselines_excl, True)):
        singles = {}
        for c in SINGLES:
            s = series(per_split, model, c)
            if len(s) == 0:
                continue
            if excl and has_ll(c):
                s = s.drop(index=EXCL_SPLIT, errors="ignore")
            singles[c] = s.mean()
        if singles:
            store[model] = max(singles, key=singles.get)

print("== best-single baseline: full-18 vs excl ==")
for m in models:
    flag = "  <-- CHANGED" if baselines_full.get(m) != baselines_excl.get(m) else ""
    print(f"  {m:22s} full={baselines_full.get(m)}  excl={baselines_excl.get(m)}{flag}")

# ------------------------------------------------- expected gain vs best single (excl rule)
rows = []
for model in models:
    base = baselines_excl.get(model)
    if base is None:
        continue
    b = series(per_split, model, base)
    if has_ll(base):
        b = b.drop(index=EXCL_SPLIT, errors="ignore")
    for cfg in ALL_CONFIGS:
        if cfg == base:
            continue
        a = series(per_split, model, cfg)
        if has_ll(cfg):
            a = a.drop(index=EXCL_SPLIT, errors="ignore")
        st = paired_stats(a, b)
        if st is None:
            continue
        rows.append({"model": model, "baseline": base, "config": cfg, **st})
eg = pd.DataFrame(rows)
eg.to_csv(os.path.join(RESULTS, "expected_gain_clean_excl_sbj9.csv"), index=False)

# ------------------------------------------------- key comparisons (excl rule)
rows = []
for model in models:
    # first transition fixed to la -> ra+rl (the manuscript Table 2 header);
    # note TinyHAR's best single flips to ll under the exclusion rule, which
    # only affects the expected-gain figure, not these stated transitions.
    for frm, to in [("la", "ra+rl"), ("ra+rl", "ra+rl+la"), ("ra+rl+la", "ra+rl+ll+la")]:
        a, b = pair(per_split, model, to, frm)
        if len(a) == 0 or len(b) == 0:
            continue
        st = paired_stats(a, b)
        if st:
            rows.append({"model": model, "from": frm, "to": to, "axis": "config", **st})

# rates at ra+rl+la (no ll -> unchanged, included for completeness)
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
        st = paired_stats(a, b)
        if st:
            rows.append({"model": model, "from": f"{rate}Hz", "to": "50Hz", "axis": "rate", **st})
ps = pd.DataFrame(rows)
ps.to_csv(os.path.join(RESULTS, "paired_stats_excl_sbj9.csv"), index=False)

# ------------------------------------------------- location interactions (excl rule)
rows = []
for model in models:
    for loc in LOCS:
        others = [l for l in LOCS if l != loc]
        for r in range(1, len(others) + 1):
            for combo in combinations(others, r):
                base = canon(combo)
                with_loc = canon(combo + (loc,))
                a, b = pair(per_split, model, with_loc, base)
                if len(a) == 0 or len(b) == 0:
                    continue
                st = paired_stats(a, b)
                if st:
                    rows.append({"model": model, "location": loc, "base": base,
                                 "n_sensors_base": len(combo), **st})
inter = pd.DataFrame(rows)
inter.to_csv(os.path.join(RESULTS, "location_interaction_excl_sbj9.csv"), index=False)

# ------------------------------------------------- marginal gain per location (excl rule)
rows = []
for model in models:
    for loc in LOCS:
        others = [l for l in LOCS if l != loc]
        base_gains = []
        for r in range(1, len(others) + 1):
            for combo in combinations(others, r):
                base = canon(combo)
                a, b = pair(per_split, model, canon(combo + (loc,)), base)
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
marg.to_csv(os.path.join(RESULTS, "marginal_gain_clean_excl_sbj9.csv"), index=False)

# ------------------------------------------------- report: what changes
old_marg = pd.read_csv(os.path.join(RESULTS, "marginal_gain_clean.csv"))
old_ps = pd.read_csv(os.path.join(RESULTS, "paired_stats.csv"))

print("\n== marginal gain per location: full-18 vs excl ==")
cmp = marg.merge(old_marg, on=["model", "location"], suffixes=("_excl", "_full"))
print(cmp.pivot(index="model", columns="location", values=["marginal_gain_full", "marginal_gain_excl"])
      .round(4).to_string())

print("\n== key paired comparisons: full-18 vs excl ==")
key = ["ra+rl+la"]  # from-config of the all-four comparison
for m in models:
    o = old_ps[(old_ps.model == m) & (old_ps.axis == "config") & (old_ps.to == "ra+rl+ll+la")]
    e = ps[(ps.model == m) & (ps.axis == "config") & (ps.to == "ra+rl+ll+la")]
    if len(o) and len(e):
        print(f"  {m:22s} all4 vs ra+rl+la: full {o.iloc[0].gain_mean:+.4f} (p={o.iloc[0].wilcoxon_p:.3f}, {int(o.iloc[0].wins)}/{int(o.iloc[0].n)})"
              f"  ->  excl {e.iloc[0].gain_mean:+.4f} (p={e.iloc[0].wilcoxon_p:.3f}, {int(e.iloc[0].wins)}/{int(e.iloc[0].n)})")

print("\n== all-four point estimate: full vs excl ==")
sub = pcm[pcm.config == "ra+rl+ll+la"]
for r in sub.itertuples():
    print(f"  {r.model:22s} full {r.mean_full:.3f} +- {r.std_full:.3f} (n={r.n_full})"
          f"  ->  excl {r.mean_excl:.3f} +- {r.std_excl:.3f} (n={r.n_excl})")

print("\n== singles range across models: full vs excl ==")
sg = pcm[pcm.config.isin(SINGLES)]
print(f"  full: {sg.mean_full.min():.3f}..{sg.mean_full.max():.3f}   "
      f"excl: {sg.mean_excl.min():.3f}..{sg.mean_excl.max():.3f}")
ll = pcm[pcm.config == "ll"]
print("  ll single per model (full -> excl):")
for r in ll.itertuples():
    print(f"    {r.model:22s} {r.mean_full:.3f} -> {r.mean_excl:.3f}")

print("\n== la as 4th sensor (base ra+rl+ll): full vs excl ==")
for m in models:
    o = old_ps  # placeholder to keep structure obvious
    oi = pd.read_csv(os.path.join(RESULTS, "location_interaction.csv"))
    o_row = oi[(oi.model == m) & (oi.location == "la") & (oi.base == "ra+rl+ll")]
    e_row = inter[(inter.model == m) & (inter.location == "la") & (inter.base == "ra+rl+ll")]
    if len(o_row) and len(e_row):
        print(f"  {m:22s} full {o_row.iloc[0].gain_mean:+.4f} (p={o_row.iloc[0].wilcoxon_p:.3f})"
              f"  ->  excl {e_row.iloc[0].gain_mean:+.4f} (p={e_row.iloc[0].wilcoxon_p:.3f}, n={int(e_row.iloc[0].n)})")

# ------------------------------------------------- figures (excl variants)
def short_model(m):
    return m.split(":")[-1].lower()

# Fig: marginal gain per location (excl) -- exhaustive-sweep models only,
# so that every bar averages over the same set of base configurations.
n_cfg = per_split.groupby("model")["sensor_config"].nunique()
full_models = [m for m in models if n_cfg.get(m, 0) == len(ALL_CONFIGS)]
print("exhaustive-sweep models shown in marginal figure:", full_models)
piv = (marg[marg.model.isin(full_models)]
       .pivot(index="model", columns="location", values="marginal_gain")
       .reindex(columns=LOCS))
fig, ax = plt.subplots(figsize=(5.8, 4.2))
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
save(fig, os.path.join(OUT, "marginal_gain_by_location_excl_sbj9"))

# Fig: expected gain vs best single (excl)
TARGETS = ["ra+rl", "ra+rl+la", "ra+rl+ll+la"]
models_with = [m for m in models if m in set(eg.model)]
ncols = 3
nrows = int(np.ceil(len(models_with) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.0 * nrows), sharey=True)
axes = np.atleast_1d(axes).ravel()
# place panels row by row; center any partial last row (e.g. a single model
# in the final row sits in the middle column, not the left one)
positions = []
for i, model in enumerate(models_with):
    row, col = divmod(i, ncols)
    n_in_row = min(ncols, len(models_with) - row * ncols)
    if n_in_row < ncols:
        col += (ncols - n_in_row) // 2
    positions.append(row * ncols + col)
for idx, model in zip(positions, models_with):
    ax = axes[idx]
    g = eg[(eg.model == model) & (eg.config.isin(TARGETS))].set_index("config").loc[TARGETS]
    xs = np.arange(3)
    ax.bar(xs, g.gain_mean, yerr=g.gain_std.fillna(0), capsize=3,
           color=[color(1), color(2), color(6)], edgecolor="#4D4D4D", linewidth=1.0,
           error_kw=dict(lw=1.0, ecolor="#4D4D4D"))
    ax.axhline(0, color="#272727", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(["ra+rl", "ra+rl+la", "all"], fontsize=8)
    ax.set_title(f"{short_model(model)} (baseline: {baselines_excl[model]})", fontsize=10)
    for x, r in zip(xs, g.itertuples()):
        va = "bottom" if r.gain_mean >= 0 else "top"
        off = 0.02 if r.gain_mean >= 0 else -0.02
        ax.text(x, r.gain_mean + off * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                f"{r.gain_mean:.2f}\n{int(r.wins)}/{int(r.n)}", ha="center", va=va,
                fontsize=7.5, color="#272727")
    style_ax(ax)
for i, ax in enumerate(axes):
    if i not in positions:
        ax.set_visible(False)
# sharey hides y tick labels outside the first column; restore them on
# centered last-row panels so the lone panel remains readable
last_row = (len(models_with) - 1) // ncols
for i in positions:
    if i // ncols == last_row and i % ncols != 0:
        axes[i].tick_params(labelleft=True)
axes[0].set_ylabel("paired macro-F1 gain vs best single sensor")
fig.suptitle("Gain of additional sensors over the best single sensor (paired per LOSO split; ll-configs excl. sbj_9 fold)",
             fontsize=11)
fig.tight_layout(pad=2)
save(fig, os.path.join(OUT, "expected_gain_paired_excl_sbj9"))

print("\nfigures written to", OUT)
