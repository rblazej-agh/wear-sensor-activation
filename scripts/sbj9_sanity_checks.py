"""Sanity checks for the sbj_9 left-leg (ll) signal outlier.

Checks (all on raw 50 Hz inertial CSVs under $HARPIPE_DATA_ROOT/raw/inertial/50hz):
  1. Per-activity comparison: mean ll x/y/z per base activity, sbj_9 vs the
     other 17 subjects — is the deviation consistent across activities?
  2. Axis pattern: which ll axes deviate for sbj_9?
  3. Whole-recording fingerprint: mean per axis over ALL samples
     (gravity bias dominates) for every subject x location — outlier scan.
  4. Time consistency: sbj_9 ll x-mean per time decile of the recording.
  5. Magnitude invariance: ll |a| during jogging, sbj_9 vs others (a pure
     orientation issue leaves the magnitude distribution unchanged).
  6. Limb-phase check: correlation of ll_x vs rl_x during jogging per subject
     (legs are anti-phase in others; a mislabeled/mismounted watch would
     break the pattern).

Outputs: results/sbj9_sanity_per_activity.csv,
         results/sbj9_sanity_subject_scan.csv; printed report.
"""
import os

import numpy as np
import pandas as pd

RAW = os.path.join(os.environ.get("HARPIPE_DATA_ROOT", "/path/to/WEAR"), "raw/inertial/50hz")
RESULTS = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "results")
LOCS = {"ra": "right_arm", "rl": "right_leg", "ll": "left_leg", "la": "left_arm"}
AXES = ["x", "y", "z"]
SUBJECTS = [f"sbj_{i}" for i in range(18)]

cols = ["label"] + [f"{v}_acc_{a}" for v in LOCS.values() for a in AXES]
data = {}
for s in SUBJECTS:
    df = pd.read_csv(os.path.join(RAW, s + ".csv"), usecols=cols,
                     dtype={"label": str}, low_memory=False)
    df["base_activity"] = df.label.str.replace(r"\s*\(.*$", "", regex=True)
    data[s] = df
print("loaded", len(data), "subjects")

# ---------------------------------------------------------------- check 1+2: per-activity
rows = []
for act in sorted(set().union(*[set(d.base_activity.dropna().unique()) for d in data.values()])):
    row = {"activity": act}
    for ax in AXES:
        col = f"left_leg_acc_{ax}"
        v9 = data["sbj_9"].loc[data["sbj_9"].base_activity == act, col].mean()
        others = [data[s].loc[data[s].base_activity == act, col].mean() for s in SUBJECTS if s != "sbj_9"]
        others = [o for o in others if np.isfinite(o)]
        row[f"sbj9_ll_{ax}"] = v9
        row[f"others_ll_{ax}_mean"] = np.mean(others)
        row[f"others_ll_{ax}_min"] = np.min(others)
        row[f"others_ll_{ax}_max"] = np.max(others)
    rows.append(row)
pa = pd.DataFrame(rows)
pa.to_csv(os.path.join(RESULTS, "sbj9_sanity_per_activity.csv"), index=False)

print("\n== check 1/2: per-activity ll axis means (sbj_9 vs others) ==")
print(f"{'activity':28s} {'sbj9 x':>8s} {'oth x':>8s} {'sbj9 y':>8s} {'oth y':>8s} {'sbj9 z':>8s} {'oth z':>8s}  x-sign-flip?")
for r in pa.itertuples():
    inv = "YES" if (r.sbj9_ll_x < 0) != (r.others_ll_x_mean < 0) else "no"
    print(f"{r.activity:28s} {r.sbj9_ll_x:8.3f} {r.others_ll_x_mean:8.3f} "
          f"{r.sbj9_ll_y:8.3f} {r.others_ll_y_mean:8.3f} {r.sbj9_ll_z:8.3f} {r.others_ll_z_mean:8.3f}  {inv}")
n_inv = sum((r.sbj9_ll_x < 0) != (r.others_ll_x_mean < 0) for r in pa.itertuples())
print(f"-> x-axis sign differs in {n_inv}/{len(pa)} activities")

# ---------------------------------------------------------------- check 3: whole-recording fingerprint + outlier scan
rows = []
for s in SUBJECTS:
    d = data[s]
    for loc, pref in LOCS.items():
        for ax in AXES:
            col = f"{pref}_acc_{ax}"
            rows.append({"subject": s, "location": loc, "axis": ax,
                         "mean": d[col].mean(), "std": d[col].std()})
scan = pd.DataFrame(rows)

def robust_z(g):
    others = g.loc[g.subject != "sbj_9", "mean"]
    med = others.median()
    mad = (others - med).abs().median()
    scale = 1.4826 * mad if mad > 0 else others.std()
    return (g["mean"] - med) / scale

scan["robust_z"] = scan.groupby(["location", "axis"], group_keys=False).apply(robust_z)
scan.to_csv(os.path.join(RESULTS, "sbj9_sanity_subject_scan.csv"), index=False)

print("\n== check 3: whole-recording axis-mean outlier scan (|robust z| > 3 vs other 17) ==")
out = scan[scan.robust_z.abs() > 3].sort_values("robust_z", key=abs, ascending=False)
print(out[["subject", "location", "axis", "mean", "robust_z"]].round(3).to_string(index=False)
      if len(out) else "no outliers")
print("\nsbj_9 row for every location/axis (robust z):")
print(scan[scan.subject == "sbj_9"][["location", "axis", "mean", "robust_z"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- check 4: time consistency (sbj_9)
d9 = data["sbj_9"]
n = len(d9)
print("\n== check 4: sbj_9 ll x-mean per time decile (whole recording) ==")
for k in range(10):
    chunk = d9.iloc[k * n // 10:(k + 1) * n // 10]
    print(f"  decile {k}: ll_x mean {chunk.left_leg_acc_x.mean():+.3f}  "
          f"ll_y {chunk.left_leg_acc_y.mean():+.3f}  ll_z {chunk.left_leg_acc_z.mean():+.3f}")

# ---------------------------------------------------------------- check 5: magnitude invariance (jogging)
print("\n== check 5: ll acceleration magnitude during jogging ==")
mags = {}
for s in SUBJECTS:
    d = data[s]
    j = d[d.base_activity == "jogging"]
    mag = np.sqrt(j.left_leg_acc_x ** 2 + j.left_leg_acc_y ** 2 + j.left_leg_acc_z ** 2)
    mags[s] = (mag.mean(), mag.std())
oth = [v for k, v in mags.items() if k != "sbj_9"]
print(f"  sbj_9:      mean |a| = {mags['sbj_9'][0]:.3f} g, std = {mags['sbj_9'][1]:.3f}")
print(f"  others:     mean |a| = {np.mean([v[0] for v in oth]):.3f} g (range {min(v[0] for v in oth):.3f}..{max(v[0] for v in oth):.3f}), "
      f"std = {np.mean([v[1] for v in oth]):.3f} (range {min(v[1] for v in oth):.3f}..{max(v[1] for v in oth):.3f})")

# ---------------------------------------------------------------- check 6: limb phase (jogging)
print("\n== check 6: corr(ll_x, rl_x) during jogging per subject ==")
cors = {}
for s in SUBJECTS:
    j = data[s][data[s].base_activity == "jogging"]
    cors[s] = j.left_leg_acc_x.corr(j.right_leg_acc_x)
for s in SUBJECTS:
    flag = "  <-- sbj_9" if s == "sbj_9" else ""
    print(f"  {s}: {cors[s]:+.3f}{flag}")
oth_c = [v for k, v in cors.items() if k != "sbj_9"]
print(f"  others: mean {np.mean(oth_c):+.3f} (range {min(oth_c):+.3f}..{max(oth_c):+.3f})")
