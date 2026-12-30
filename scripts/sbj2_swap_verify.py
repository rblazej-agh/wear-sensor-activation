"""Characterize sbj_2 arm signal outlier and map ALL fold-level outliers.

1. Confirm wear_split_3.json validation subject = sbj_2.
2. Full outlier scan: per-fold macro-F1 for every model x config (clean 50 Hz);
   flag folds that are extreme outliers vs that config's other folds.
3. Cross-side consistency test for sbj_2 (and sbj_1, sbj_5 for reference):
   does subject X's ra vector match the OTHER subjects' la consensus better
   than their ra consensus (and vice versa)? Uses whole-recording mean,
   jogging mean, jogging std triple.
"""
import json
import os

import numpy as np
import pandas as pd

DATA_ROOT = os.environ.get("HARPIPE_DATA_ROOT", "/path/to/WEAR")
RAW = os.path.join(DATA_ROOT, "raw/inertial/50hz")
ANN = os.path.join(DATA_ROOT, "annotations/60fps")
RESULTS = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "results")
LOCS = {"ra": "right_arm", "rl": "right_leg", "ll": "left_leg", "la": "left_arm"}
AXES = ["x", "y", "z"]
SUBJECTS = [f"sbj_{i}" for i in range(18)]

# ---------------------------------------------------------------- 1. split mapping
for n in [3, 10]:
    d = json.load(open(os.path.join(ANN, f"wear_split_{n}.json")))
    val = [k for k, v in d["database"].items() if v.get("subset") == "Validation"]
    print(f"wear_split_{n}.json validation subject: {val}")

# ---------------------------------------------------------------- 2. fold x config anomaly scan
df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
df = df[df.get("epochs", 50) != 3]
df["fault"] = df["fault"].fillna("clean")
df = df.groupby(["model", "sensor_config", "rate_hz", "split", "seed", "fault"],
                as_index=False)[["test_macro_f1"]].mean()
df = df[(df.fault == "clean") & (df.rate_hz == 50) & (df.model != "moment")]
ps = df.groupby(["model", "sensor_config", "split"], as_index=False)["test_macro_f1"].mean()

print("\n== fold-level anomaly scan (F1 < 0.55 or robust z < -3 vs config's other folds) ==")
flags = []
for (m, cfg), g in ps.groupby(["model", "sensor_config"]):
    s = g.set_index("split")["test_macro_f1"]
    if len(s) < 10:
        continue
    med = s.median()
    mad = (s - med).abs().median()
    scale = 1.4826 * mad if mad > 0 else s.std()
    z = (s - med) / scale
    for split, v in s.items():
        if v < 0.55 or z[split] < -3:
            flags.append({"model": m, "config": cfg, "split": split,
                          "f1": v, "config_median": med, "robust_z": z[split]})
fl = pd.DataFrame(flags)
if len(fl):
    print(fl.round(3).to_string(index=False))
else:
    print("no flags")
fl.to_csv(os.path.join(RESULTS, "fold_anomaly_scan.csv"), index=False)

print("\n== cnn ra+rl+la per-fold F1 (all 18) ==")
s = ps[(ps.model == "cnn") & (ps.sensor_config == "ra+rl+la")].set_index("split")["test_macro_f1"]
for split in sorted(s.index, key=lambda x: int(x.split("_")[1])):
    print(f"  {split}: {s[split]:.3f}")

# ---------------------------------------------------------------- 3. swap test
data = {}
for s in SUBJECTS:
    cols = ["label"] + [f"{v}_acc_{a}" for v in LOCS.values() for a in AXES]
    d = pd.read_csv(os.path.join(RAW, s + ".csv"), usecols=cols,
                    dtype={"label": str}, low_memory=False)
    d["base_activity"] = d.label.str.replace(r"\s*\(.*$", "", regex=True)
    data[s] = d


def vec(d, pref):
    cols = [f"{pref}_acc_{a}" for a in AXES]
    whole = d[cols].mean().to_numpy()
    jog = d[d.base_activity == "jogging"]
    return whole, jog[cols].mean().to_numpy(), jog[cols].std().to_numpy()


V = {(s, loc): vec(data[s], pref) for s in SUBJECTS for loc, pref in LOCS.items()}

print("\n== swap test: does subject X's ra match others' LA consensus (and la match RA)? ==")
for subj in ["sbj_2", "sbj_1", "sbj_5", "sbj_9"]:
    others = [s for s in SUBJECTS if s != subj]
    for own, other in [("ra", "la"), ("la", "ra")]:
        own_v = V[(subj, own)]
        same = [V[(s, own)] for s in others]
        opp = [V[(s, other)] for s in others]
        def err(ref):
            e = 0.0
            for i in range(3):  # whole, jogging mean, jogging std
                r = np.median([v[i] for v in ref], axis=0)
                e += np.linalg.norm(own_v[i] - r)
            return e
        e_same, e_opp = err(same), err(opp)
        verdict = "SWAPPED" if e_opp < e_same else "same-side"
        print(f"  {subj} {own}: err vs own-side consensus {e_same:.3f} | "
              f"vs opposite-side consensus {e_opp:.3f}  -> {verdict}")
