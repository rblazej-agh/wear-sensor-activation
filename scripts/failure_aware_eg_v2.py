"""Failure-aware activation rule: expected gain under independent sensor failures.

Model (per-sensor independent failures):
  each ACTIVE sensor fails independently with probability p;
  E[F1(config)](p) = F1_clean(config) - p * sum_{loc in config} L(config, loc)
  EG(p) = E[F1(ra+rl+la)](p) - E[F1(ra+rl)](p)
        = g_clean - p * (sumL_3 - sumL_2)
where L(config, loc) is the measured macro-F1 loss when location loc fails in
that config. The expectation is exact to first order in p and exact under the
assumption that losses of simultaneously failed sensors add (multi-fault
interactions were not measured). EG is linear in p; the slope sign determines
whether EG increases with p: this happens only if the redundancy benefit
(smaller per-fault losses with more sensors) outweighs the extra exposed
sensor, i.e. iff sumL_3 < sumL_2.

Losses use MATCHED fault injections only (same fault type+severity measured in
both configs): swap:ra@1.0, dropout:rl@0.5, gap:rl@0.5; plus stuck:la@1.0 for
the added sensor (la is not active in ra+rl). Coverage is sparse - see
limitations note in the output.

Outputs:
  results/failure_aware_activation_v2.csv   components + EG(p) grid per model
  results/figures_pub/failure_aware_activation.{pdf,png}   regenerated Fig. 13
"""
import os
import sys

import numpy as np
import pandas as pd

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
BASE_CFG, ADD_CFG = "ra+rl", "ra+rl+la"
P_GRID = np.round(np.arange(0, 0.55, 0.05), 2)

# matched fault injections available in both configs (from fault_impact.csv)
MATCHED = {"ra": ["swap:ra@1.0"], "rl": ["dropout:rl@0.5", "gap:rl@0.5"]}
ADDED_LOC_FAULT = {"la": ["stuck:la@1.0"]}

# ---------------------------------------------------------------- clean F1 means
df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df = df[df.get("epochs", 50) != 3]
df["fault"] = df["fault"].fillna("clean")
df = df.groupby(["model", "sensor_config", "rate_hz", "split", "seed", "fault"],
                as_index=False)[["test_macro_f1"]].mean()
df = df[(df.fault == "clean") & (df.rate_hz == 50) & (df.model != "moment")]
f1 = df.groupby(["model", "sensor_config"])["test_macro_f1"].mean()

# ---------------------------------------------------------------- fault losses
fi = pd.read_csv(os.path.join(RESULTS, "fault_impact.csv"))
fi["loss"] = -fi.delta_f1


def loss(model, cfg, fault):
    r = fi[(fi.model == model) & (fi.sensor_config == cfg) & (fi.fault == fault)]
    return float(r.loss.iloc[0]) if len(r) else np.nan


rows = []
for model in sorted(fi.model.unique()):
    if (model, BASE_CFG) not in f1.index or (model, ADD_CFG) not in f1.index:
        continue
    g_clean = float(f1[(model, ADD_CFG)] - f1[(model, BASE_CFG)])
    L2 = {loc: float(np.nanmean([loss(model, BASE_CFG, f) for f in faults]))
          for loc, faults in MATCHED.items()}
    L3 = {loc: float(np.nanmean([loss(model, ADD_CFG, f) for f in faults]))
          for loc, faults in MATCHED.items()}
    L3["la"] = float(np.nanmean([loss(model, ADD_CFG, f) for f in ADDED_LOC_FAULT["la"]]))
    sumL2 = sum(L2.values())
    sumL3 = sum(L3.values())
    slope = -(sumL3 - sumL2)          # dEG/dp
    p_star = g_clean / (sumL3 - sumL2) if slope < 0 else np.inf  # EG(p*)=0
    # old model, recomputed from the same clean inputs, for comparison
    l2_all = float(fi[(fi.model == model) & (fi.sensor_config == BASE_CFG)].loss.mean())
    l3_all = float(fi[(fi.model == model) & (fi.sensor_config == ADD_CFG)].loss.mean())
    row = {"model": model, "g_clean": g_clean,
           "L2_ra": L2["ra"], "L2_rl": L2["rl"],
           "L3_ra": L3["ra"], "L3_rl": L3["rl"], "L3_la": L3["la"],
           "sumL2": sumL2, "sumL3": sumL3, "slope_dEG_dp": slope,
           "p_star_activate_below": p_star,
           "old_L2_mean_all_faults": l2_all, "old_L3_mean_all_faults": l3_all,
           "old_slope": -(l3_all - l2_all)}
    for p in P_GRID:
        row[f"EG_p{p:.2f}"] = g_clean + slope * p
        row[f"EGold_p{p:.2f}"] = (1 - p) * g_clean - p * (l3_all - l2_all)
    rows.append(row)

eg = pd.DataFrame(rows)
eg.to_csv(os.path.join(RESULTS, "failure_aware_activation_v2.csv"), index=False)

cols = ["model", "g_clean", "sumL2", "sumL3", "slope_dEG_dp", "p_star_activate_below",
        "old_L2_mean_all_faults", "old_L3_mean_all_faults", "old_slope"]
print("== reformulated model (per-sensor independent failures) ==")
print(eg[cols].round(4).to_string(index=False))
print("\nEG(p) new vs old:")
for _, r in eg.iterrows():
    new = [r[f"EG_p{p:.2f}"] for p in [0.0, 0.25, 0.5]]
    old = [r[f"EGold_p{p:.2f}"] for p in [0.0, 0.25, 0.5]]
    print(f"  {r['model']}: new={[round(v,4) for v in new]} old={[round(v,4) for v in old]}")

# mathematical checks
print("\n== checks ==")
for _, r in eg.iterrows():
    assert abs(r["EG_p0.00"] - r["g_clean"]) < 1e-12, "EG(0) must equal g_clean"
    # exact enumeration over failure subsets under the additivity assumption
    locs3 = ["ra", "rl", "la"]
    L3 = {"ra": r["L3_ra"], "rl": r["L3_rl"], "la": r["L3_la"]}
    f1_clean3 = float(f1[(r["model"], ADD_CFG)])
    for p in [0.1, 0.3, 0.5]:
        e = 0.0
        for mask in range(8):
            S = [locs3[i] for i in range(3) if mask & (1 << i)]
            prob = (p ** len(S)) * ((1 - p) ** (3 - len(S)))
            e += prob * (f1_clean3 - sum(L3[l] for l in S))
        lin = f1_clean3 - p * r["sumL3"]
        assert abs(e - lin) < 1e-9, "enumeration must match linear form under additivity"
print("EG(0)=g_clean and subset-enumeration == linear form: OK (additivity assumption)")

# ---------------------------------------------------------------- figure (Fig. 13)
fig, ax = plt.subplots(figsize=(6.8, 4.4))
for i, (_, r) in enumerate(eg.iterrows()):
    xs = P_GRID
    ys = [r[f"EG_p{p:.2f}"] for p in P_GRID]
    name = r["model"].split(":")[-1].lower()
    p_star = r["p_star_activate_below"]
    label = f"{name} (p*={p_star:.2f})" if np.isfinite(p_star) else name
    ax.plot(xs, ys, "o-", lw=2, ms=4, color=color(i), markeredgecolor=edge(i), label=label)
ax.axhline(0, color="#272727", lw=1)
ax.set_xlabel("per-sensor failure probability p (each active sensor fails independently)")
ax.set_ylabel("expected macro-F1 gain of activating la")
ax.set_title("Failure-aware activation: expected gain of adding la to ra+rl")
ax.legend(fontsize=8.5)
style_ax(ax)
fig.tight_layout(pad=2)
save(fig, os.path.join(OUT, "failure_aware_activation"))
print("\nfigure written to", OUT)
print("\nLIMITATION: fault coverage is sparse and asymmetric (matched pairs:")
print("swap:ra@1.0, dropout:rl@0.5, gap:rl@0.5; stuck:la@1.0 for la only).")
print("A matched full-factorial fault evaluation (each fault x location x both")
print("configs, inference-only on stored models) is needed for definitive numbers.")
