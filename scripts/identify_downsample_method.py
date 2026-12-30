"""Identify the authors' 25hz/10hz downsampling method empirically.

Compares the authors' downsampled files against candidate decimations of the
50hz files: block-mean (ours), first/middle/last sample of each bin (the
authors' 50hz creation used resample('20ms').first(), i.e. first-of-bin).
"""
import os

import numpy as np
import pandas as pd

RAW = os.path.join(os.environ.get("HARPIPE_DATA_ROOT", "/path/to/WEAR"), "raw/inertial")

for sbj in ["sbj_0", "sbj_9", "sbj_2"]:
    for ch in ["right_arm_acc_x", "left_leg_acc_x"]:
        x50 = pd.read_csv(f"{RAW}/50hz/{sbj}.csv", usecols=[ch])[ch].to_numpy(dtype=np.float64)
        v = ~np.isnan(x50)
        x50 = np.interp(np.arange(len(x50)), np.flatnonzero(v), x50[v])
        for dirn, k in [("25hz", 2), ("10hz", 5)]:
            xa = pd.read_csv(f"{RAW}/{dirn}/{sbj}.csv", usecols=[ch])[ch].to_numpy(dtype=np.float64)
            v = ~np.isnan(xa)
            xa = np.interp(np.arange(len(xa)), np.flatnonzero(v), xa[v])
            n = min(len(xa), len(x50) // k)
            a = xa[:n]
            bins = x50[:n * k].reshape(n, k)
            cands = {
                "block-mean (ours)": bins.mean(axis=1),
                "first-of-bin": bins[:, 0],
                "middle-of-bin": bins[:, k // 2],
                "last-of-bin": bins[:, -1],
            }
            print(f"{sbj} {ch} {dirn}:")
            for name, b in cands.items():
                r = np.corrcoef(a, b)[0, 1]
                rmse = np.sqrt(np.mean((a - b) ** 2))
                print(f"   {name:20s} r={r:.5f} rmse={rmse:.5f}")
