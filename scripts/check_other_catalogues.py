"""Check 2 things about the other WEAR inertial catalogues:

1. Do the sbj_9 (ll) and sbj_2 (arm) signal outliers also appear in
   the authors' other catalogues: 10hz/, 25hz/ (all 4 locations, sbj_0-17),
   right_w/ (right arm only), right_w_and_a/ (right arm + right leg)?
2. Does our resample() (block-mean decimation) track the authors' 25hz/10hz
   files? Per-channel Pearson r, RMSE, best lag.

Outputs: printed report + results/catalogue_checks.csv
"""
import os

import numpy as np
import pandas as pd

RAW = os.path.join(os.environ.get("HARPIPE_DATA_ROOT", "/path/to/WEAR"), "raw/inertial")
RESULTS = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "results")
SUBJECTS = [f"sbj_{i}" for i in range(18)]  # other catalogues only cover sbj_0-17
AX = ["x", "y", "z"]


def load(dirn, sbj, cols):
    return pd.read_csv(os.path.join(RAW, dirn, sbj + ".csv"), usecols=cols,
                       dtype={"label": str}, low_memory=False)


def base_act(df):
    return df.label.str.replace(r"\s*\(.*$", "", regex=True)


print("=" * 70)
print("PART 1: anomaly prevalence in other catalogues")
print("=" * 70)

# ---- 1a: 10hz and 25hz (all four locations) ----
for dirn in ["10hz", "25hz"]:
    cols = ["label", "left_leg_acc_x", "right_arm_acc_x", "left_arm_acc_x",
            "right_arm_acc_y", "left_arm_acc_y", "right_arm_acc_z", "left_arm_acc_z"]
    ll_jog_x, ra_whole, la_whole = {}, {}, {}
    ra_vec, la_vec = {}, {}
    for s in SUBJECTS:
        df = load(dirn, s, cols)
        act = base_act(df)
        ll_jog_x[s] = df.loc[act == "jogging", "left_leg_acc_x"].mean()
        ra_whole[s] = df.right_arm_acc_x.mean()
        la_whole[s] = df.left_arm_acc_x.mean()
        ra_vec[s] = df[["right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z"]].mean().to_numpy()
        la_vec[s] = df[["left_arm_acc_x", "left_arm_acc_y", "left_arm_acc_z"]].mean().to_numpy()
    oth = [s for s in SUBJECTS if s != "sbj_9"]
    print(f"\n-- {dirn} --")
    print(f"  sbj_9 ll x-mean (jogging): {ll_jog_x['sbj_9']:+.3f} | others range "
          f"{min(ll_jog_x[s] for s in oth):+.3f}..{max(ll_jog_x[s] for s in oth):+.3f}"
          f"  -> {'INVERTED (anomaly present)' if ll_jog_x['sbj_9'] < 0 else 'normal'}")
    oth2 = [s for s in SUBJECTS if s not in ("sbj_2",)]
    print(f"  sbj_2 ra x whole-rec mean: {ra_whole['sbj_2']:+.3f} | others median "
          f"{np.median([ra_whole[s] for s in oth2]):+.3f}")
    print(f"  sbj_2 la x whole-rec mean: {la_whole['sbj_2']:+.3f} | others median "
          f"{np.median([la_whole[s] for s in oth2]):+.3f}")
    # swap test: sbj_2 ra vector vs others' ra consensus and others' la consensus
    cons_ra = np.median([ra_vec[s] for s in oth2], axis=0)
    cons_la = np.median([la_vec[s] for s in oth2], axis=0)
    e_own = np.linalg.norm(ra_vec["sbj_2"] - cons_ra)
    e_opp = np.linalg.norm(ra_vec["sbj_2"] - cons_la)
    print(f"  sbj_2 ra swap test: err vs own-side {e_own:.3f} | vs opposite-side {e_opp:.3f}"
          f"  -> {'SWAPPED (anomaly present)' if e_opp < e_own else 'same-side'}")

# ---- 1b: right_w (right arm only) ----
print("\n-- right_w (right arm only) --")
cols = ["label", "right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z"]
rw_vec = {}
for s in SUBJECTS:
    df = load("right_w", s, cols)
    rw_vec[s] = df[["right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z"]].mean().to_numpy()
# reference consensuses from the 50hz catalogue (all four locations)
ref = {}
for s in SUBJECTS:
    df = load("50hz", s, ["right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z",
                          "left_arm_acc_x", "left_arm_acc_y", "left_arm_acc_z"])
    ref[s] = (df[["right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z"]].mean().to_numpy(),
              df[["left_arm_acc_x", "left_arm_acc_y", "left_arm_acc_z"]].mean().to_numpy())
oth = [s for s in SUBJECTS if s != "sbj_2"]
cons_ra50 = np.median([ref[s][0] for s in oth], axis=0)
cons_la50 = np.median([ref[s][1] for s in oth], axis=0)
print(f"  sbj_2 right_w vector: {np.round(rw_vec['sbj_2'], 3)}")
print(f"  50hz others' RA consensus: {np.round(cons_ra50, 3)} | LA consensus: {np.round(cons_la50, 3)}")
print(f"  err vs RA consensus {np.linalg.norm(rw_vec['sbj_2'] - cons_ra50):.3f} | "
      f"vs LA consensus {np.linalg.norm(rw_vec['sbj_2'] - cons_la50):.3f}"
      f"  -> {'matches LEFT arm (swap propagated)' if np.linalg.norm(rw_vec['sbj_2'] - cons_la50) < np.linalg.norm(rw_vec['sbj_2'] - cons_ra50) else 'matches RIGHT arm'}")
# identity check: is right_w just a column copy of 50hz right_arm?
for s in ["sbj_0", "sbj_2", "sbj_9"]:
    a = load("right_w", s, ["right_arm_acc_x"]).right_arm_acc_x.to_numpy()
    b = load("50hz", s, ["right_arm_acc_x"]).right_arm_acc_x.to_numpy()
    n = min(len(a), len(b))
    r = np.corrcoef(a[:n], b[:n])[0, 1]
    print(f"  identity check {s}: corr(right_w ra_x, 50hz ra_x) = {r:.4f} (n={n})")

# ---- 1c: right_w_and_a (right arm + right leg) ----
print("\n-- right_w_and_a (right arm + right leg) --")
cols = ["right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z",
        "right_leg_acc_x", "right_leg_acc_y", "right_leg_acc_z"]
rwa = {}
for s in SUBJECTS:
    df = load("right_w_and_a", s, cols)
    rwa[s] = df.mean().to_numpy()
print(f"  sbj_2 vector: {np.round(rwa['sbj_2'], 3)}")
print(f"  err of sbj_2 ra-part vs 50hz RA consensus {np.linalg.norm(rwa['sbj_2'][:3] - cons_ra50):.3f} | "
      f"vs LA consensus {np.linalg.norm(rwa['sbj_2'][:3] - cons_la50):.3f}")
cons_rl50 = np.median([load("50hz", s, ["right_leg_acc_x", "right_leg_acc_y", "right_leg_acc_z"]).mean().to_numpy()
                       for s in oth], axis=0)
print(f"  sbj_2 rl-part vs 50hz RL consensus: err {np.linalg.norm(rwa['sbj_2'][3:] - cons_rl50):.3f}"
      f"  (legs expected normal)")

print()
print("=" * 70)
print("PART 2: our resample() vs authors' 25hz/10hz files")
print("=" * 70)


def our_resample(x, fs_in, fs_out):
    """Replicates harpipe.data.adapters.resample for integer ratios."""
    k = int(round(fs_in / fs_out))
    n_trim = (len(x) // k) * k
    return x[:n_trim].reshape(-1, k).mean(axis=1)


rows = []
for s in SUBJECTS:
    for ch in ["right_arm_acc_x", "left_leg_acc_x"]:
        x50 = load("50hz", s, [ch])[ch].to_numpy(dtype=np.float64)
        # replicate adapter NaN interpolation
        valid = ~np.isnan(x50)
        if valid.sum() >= 2:
            x50 = np.interp(np.arange(len(x50)), np.flatnonzero(valid), x50[valid])
        for dirn, fs in [("25hz", 25), ("10hz", 10)]:
            xa = load(dirn, s, [ch])[ch].to_numpy(dtype=np.float64)
            valid = ~np.isnan(xa)
            if valid.sum() >= 2:
                xa = np.interp(np.arange(len(xa)), np.flatnonzero(valid), xa[valid])
            xo = our_resample(x50, 50, fs)
            n = min(len(xo), len(xa))
            a, b = xo[:n], xa[:n]
            r = np.corrcoef(a, b)[0, 1]
            rmse = float(np.sqrt(np.mean((a - b) ** 2)))
            # best lag in output samples
            best_r, best_lag = -2, 0
            for lag in range(-6, 7):
                if lag >= 0:
                    aa, bb = a[:n - lag], b[lag:n]
                else:
                    aa, bb = a[-lag:n], b[:n + lag]
                if len(aa) > 100:
                    rr = np.corrcoef(aa, bb)[0, 1]
                    if rr > best_r:
                        best_r, best_lag = rr, lag
            rows.append({"subject": s, "channel": ch, "catalogue": dirn,
                         "n_ours": len(xo), "n_authors": len(xa),
                         "pearson_r": r, "rmse": rmse,
                         "best_r": best_r, "best_lag": best_lag})
            print(f"  {s} {ch:16s} {dirn}: r={r:.4f} rmse={rmse:.4f} "
                  f"(best r={best_r:.4f} at lag {best_lag:+d}) n_ours={len(xo)} n_auth={len(xa)}")

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RESULTS, "catalogue_checks.csv"), index=False)
print("\nsummary by catalogue/channel:")
print(out.groupby(["catalogue", "channel"])[["pearson_r", "rmse", "best_r"]].mean().round(4).to_string())
print("\nwrote results/catalogue_checks.csv")
