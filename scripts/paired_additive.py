"""Paired statistics for additive activation steps (base config contained in target).

Addresses the author's revision request: Table 2 should compare transitions where
the sensor set of the "from" configuration is present in the "to" configuration
(pure activation of an additional sensor), analogously to ra+rl -> ra+rl+la:
  1->2: ra -> ra+rl
  2->3: ra+rl -> ra+rl+la
  3->4: ra+rl+la -> ra+rl+ll+la (all four)

Rule (option b, sbj_9): any comparison in which either side contains ll drops
fold loso_10 (n=17); other comparisons keep all 18 folds. Clean 50 Hz runs only,
canonical config names, MOMENT and legacy alias rows excluded (as in
gain_stats_clean.py).

Output: results/paired_additive.csv
"""
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

RESULTS = os.environ.get("HARPIPE_RESULTS", "results")
LOCS = ["ra", "rl", "ll", "la"]
ALL_CONFIGS = ["+".join(c) for r in range(1, 5) for c in combinations(LOCS, r)]
EXCL_SPLIT = "loso_10"  # test subject sbj_9 (ll signal outlier)
RNG = np.random.default_rng(0)
N_BOOT = 10000

TRANSITIONS = [
    ("ra", "ra+rl", "1->2"),
    ("ra+rl", "ra+rl+la", "2->3"),
    ("ra+rl+la", "ra+rl+ll+la", "3->4"),
]


def load_clean():
    df = pd.read_csv(os.path.join(RESULTS, "summary.csv")).dropna(subset=["test_nll"])
    df = df[df.get("epochs", 50) != 3]
    df["fault"] = df["fault"].fillna("clean")
    df = df.groupby(["model", "sensor_config", "rate_hz", "split", "seed", "fault"],
                    as_index=False)[["test_macro_f1"]].mean()
    df = df[(df.fault == "clean") & (df.rate_hz == 50)]
    df = df[df.sensor_config.isin(ALL_CONFIGS)]
    df = df[df.model != "moment"]  # 10s/5s windows, supplement only
    per_split = df.groupby(["model", "sensor_config", "split"],
                           as_index=False)["test_macro_f1"].mean()
    return per_split


def series(per_split, model, cfg):
    s = per_split[(per_split.model == model) & (per_split.sensor_config == cfg)]
    return s.set_index("split")["test_macro_f1"]


def has_ll(cfg):
    return "ll" in cfg.split("+")


def paired_stats(a, b, drop_split=None):
    common = a.index.intersection(b.index)
    if drop_split is not None:
        common = common[common != drop_split]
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


def main():
    per_split = load_clean()
    models = sorted(per_split.model.unique())
    rows = []
    for model in models:
        for frm, to, step in TRANSITIONS:
            a, b = series(per_split, model, to), series(per_split, model, frm)
            if len(a) == 0 or len(b) == 0:
                continue
            drop = EXCL_SPLIT if (has_ll(frm) or has_ll(to)) else None
            st = paired_stats(a, b, drop_split=drop)
            if st:
                rows.append({"model": model, "from": frm, "to": to, "step": step, **st})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "paired_additive.csv"), index=False)
    cols = ["model", "step", "from", "to", "gain_mean", "wins", "n",
            "wilcoxon_p", "ci_lo", "ci_hi"]
    print(out[cols].round(4).to_string(index=False))
    print("\nwritten:", os.path.join(RESULTS, "paired_additive.csv"))


if __name__ == "__main__":
    main()
