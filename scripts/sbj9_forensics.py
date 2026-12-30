"""Characterize the sensor signal outliers for sbj_9 (ll) and sbj_2 (ra, la).

Method: static (gravity-dominated) 1 s windows give the gravity vector in
watch coordinates; the jogging mean vector gives a second, non-parallel
constraint. Testing all 48 signed permutation matrices against both vectors
characterizes the relationship between the outlier signals and the
cross-subject consensus.

Also: per-axis std triples during jogging (std is sign-invariant), and a
check whether sbj_2's arm readings affect its test fold (loso_3) performance.
"""
import itertools
import os

import numpy as np
import pandas as pd

RAW = os.path.join(os.environ.get("HARPIPE_DATA_ROOT", "/path/to/WEAR"), "raw/inertial/50hz")
RESULTS = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "results")
LOCS = {"ra": "right_arm", "rl": "right_leg", "ll": "left_leg", "la": "left_arm"}
AXES = ["x", "y", "z"]
SUBJECTS = [f"sbj_{i}" for i in range(18)]

data = {}
for s in SUBJECTS:
    cols = ["label"] + [f"{v}_acc_{a}" for v in LOCS.values() for a in AXES]
    df = pd.read_csv(os.path.join(RAW, s + ".csv"), usecols=cols,
                     dtype={"label": str}, low_memory=False)
    df["base_activity"] = df.label.str.replace(r"\s*\(.*$", "", regex=True)
    data[s] = df
print("loaded", len(data))


def vectors(df, pref):
    """Return (static gravity vector, jogging mean vector, jogging std triple)."""
    cols = [f"{pref}_acc_{a}" for a in AXES]
    X = df[cols].to_numpy()
    n = len(X) // 50 * 50
    B = X[:n].reshape(-1, 50, 3)
    mean = B.mean(axis=1)
    std = B.std(axis=1)
    mag = np.linalg.norm(mean, axis=1)
    static = (np.abs(mag - 1.0) < 0.03) & (std.max(axis=1) < 0.03)
    g = mean[static].mean(axis=0) if static.any() else np.full(3, np.nan)
    jog = df.base_activity == "jogging"
    m = df.loc[jog, cols].mean().to_numpy()
    sd = df.loc[jog, cols].std().to_numpy()
    return g, m, sd, int(static.sum())


# ---------------------------------------------------------------- gather vectors
V = {}
for s in SUBJECTS:
    for loc, pref in LOCS.items():
        V[(s, loc)] = vectors(data[s], pref)

# ---------------------------------------------------------------- signed permutations
perms = []
for p in itertools.permutations(range(3)):
    for signs in itertools.product([1, -1], repeat=3):
        P = np.zeros((3, 3))
        for i, (j, sg) in enumerate(zip(p, signs)):
            P[i, j] = sg
        perms.append((p, signs, P, round(np.linalg.det(P))))


def describe(p, signs, det):
    axes = "xyz"
    mapping = ", ".join(f"{axes[i]}'={'' if signs[i] > 0 else '-'}{axes[p[i]]}" for i in range(3))
    kind = "rotation" if det > 0 else "reflection"
    return f"[{mapping}] det={det:+d} {kind}"


def best_transform(loc, subject, exclude=()):
    """Best signed permutation mapping consensus vectors -> subject vectors."""
    others = [s for s in SUBJECTS if s != subject and s not in exclude]
    g_cons = np.median([V[(s, loc)][0] for s in others], axis=0)
    m_cons = np.median([V[(s, loc)][1] for s in others], axis=0)
    g_sub, m_sub = V[(subject, loc)][0], V[(subject, loc)][1]
    scored = []
    for p, signs, P, det in perms:
        err = np.linalg.norm(P @ g_cons - g_sub) + np.linalg.norm(P @ m_cons - m_sub)
        scored.append((err, p, signs, P, det))
    scored.sort(key=lambda t: t[0])
    return g_cons, m_cons, g_sub, m_sub, scored


for subject, loc in [("sbj_9", "ll"), ("sbj_2", "ra"), ("sbj_2", "la"), ("sbj_9", "ra")]:
    g_cons, m_cons, g_sub, m_sub, scored = best_transform(loc, subject)
    print(f"\n== {subject} {loc} ==")
    print(f"  consensus static g = {np.round(g_cons, 3)}  jogging mean = {np.round(m_cons, 3)}")
    print(f"  {subject} static g = {np.round(g_sub, 3)}  jogging mean = {np.round(m_sub, 3)}"
          f"  (static windows: {V[(subject, loc)][3]})")
    print(f"  {subject} jogging std triple = {np.round(V[(subject, loc)][2], 3)}")
    oth_sd = np.median([V[(s, loc)][2] for s in SUBJECTS if s != subject], axis=0)
    print(f"  others' jogging std triple (median) = {np.round(oth_sd, 3)}")
    for err, p, signs, P, det in scored[:3]:
        print(f"  candidate (err {err:.3f}): {describe(p, signs, det)}")

# ---------------------------------------------------------------- sbj_2 fold impact
print("\n== does sbj_2's arm anomaly affect its test fold (loso_3)? ==")
df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df = df[df.get("epochs", 50) != 3]
df["fault"] = df["fault"].fillna("clean")
df = df.groupby(["model", "sensor_config", "rate_hz", "split", "seed", "fault"],
                as_index=False)[["test_macro_f1"]].mean()
df = df[(df.fault == "clean") & (df.rate_hz == 50) & (df.model == "cnn")]
ps = df.groupby(["sensor_config", "split"], as_index=False)["test_macro_f1"].mean()
for cfg in ["ra", "la", "ra+rl", "ra+rl+la", "ra+rl+ll+la"]:
    s = ps[ps.sensor_config == cfg].set_index("split")["test_macro_f1"]
    if len(s) == 0:
        continue
    others = s.drop(index="loso_3", errors="ignore")
    print(f"  cnn {cfg:12s}: loso_3 (test=sbj_2) = {s.get('loso_3', float('nan')):.3f}"
          f"  vs other folds mean {others.mean():.3f} (min {others.min():.3f})")
# same for sbj_9 fold for reference
print("  (reference) cnn ra+rl+la: loso_10 (test=sbj_9) = "
      f"{ps[ps.sensor_config=='ra+rl+la'].set_index('split')['test_macro_f1'].get('loso_10', float('nan')):.3f}")
