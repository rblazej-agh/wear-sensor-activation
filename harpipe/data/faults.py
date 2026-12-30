import hashlib

import numpy as np

from .adapters import LOCATION_CHANNELS

LOC_PREFIX = {"ra": "right_arm", "rl": "right_leg", "ll": "left_leg", "la": "left_arm"}


def location_indices(channels, locations):
    idx = []
    for loc in locations:
        prefix = LOC_PREFIX[loc]
        idx += [i for i, c in enumerate(channels) if c.startswith(prefix)]
    return idx


def apply_faults(X, channels, faults, seed):
    if not faults:
        return X, np.zeros(X.shape[0], dtype=bool)
    X = X.copy()
    key = hashlib.sha1(repr(sorted(faults, key=str)).encode()).hexdigest()[:8]
    rng = np.random.RandomState(seed + int(key, 16) % (2**31))
    n = X.shape[0]
    hit_all = np.zeros(n, dtype=bool)
    for f in faults:
        ftype = f["type"]
        locs = f.get("locations", [])
        idx = location_indices(channels, locs)
        if not idx:
            continue
        p = float(f.get("window_prob", f.get("prob", 1.0)))
        hit = rng.rand(n) < p
        hit_all |= hit
        if ftype == "dropout":
            X[np.ix_(hit, idx, np.arange(X.shape[2]))] = 0.0
        elif ftype == "sample_dropout":
            mask = (rng.rand(hit.sum(), len(idx), X.shape[2]) < p)
            X[np.ix_(np.flatnonzero(hit), idx, np.arange(X.shape[2]))][mask] = 0.0
        elif ftype == "noise":
            sigma = float(f.get("sigma", 0.5))
            X[np.ix_(hit, idx, np.arange(X.shape[2]))] += rng.normal(0, sigma, size=(hit.sum(), len(idx), X.shape[2])).astype(np.float32)
        elif ftype == "bias":
            X[np.ix_(hit, idx, np.arange(X.shape[2]))] += float(f.get("value", 0.5))
        elif ftype == "scale":
            X[np.ix_(hit, idx, np.arange(X.shape[2]))] *= float(f.get("factor", 1.5))
        elif ftype == "stuck":
            X[np.ix_(hit, idx, np.arange(X.shape[2]))] = X[hit][:, idx, :1]
        elif ftype == "swap":
            other = f.get("with", [])
            idx2 = location_indices(channels, other)
            if idx2 and len(idx2) == len(idx):
                tmp = X[np.ix_(hit, idx, np.arange(X.shape[2]))].copy()
                X[np.ix_(hit, idx, np.arange(X.shape[2]))] = X[np.ix_(hit, idx2, np.arange(X.shape[2]))]
                X[np.ix_(hit, idx2, np.arange(X.shape[2]))] = tmp
        elif ftype == "gap":
            gap_len = max(1, int(float(f.get("gap_sec", 1.0)) * (X.shape[2] / (X.shape[2] / 1.0))))
            W = X.shape[2]
            fs_est = W / 4.0
            gap_len = max(1, int(float(f.get("gap_sec", 1.0)) * fs_est))
            for i in np.flatnonzero(hit):
                start = rng.randint(0, max(1, W - gap_len))
                X[i, idx, start:start + gap_len] = 0.0
        elif ftype == "duplicate":
            W = X.shape[2]
            fs_est = W / 4.0
            block = max(1, int(float(f.get("block_sec", 0.5)) * fs_est))
            for i in np.flatnonzero(hit):
                start = rng.randint(0, max(1, W - block))
                reps = int(f.get("reps", 2))
                for r in range(1, reps):
                    dst_start = start + block * r
                    end = min(W, dst_start + block)
                    L = end - dst_start
                    if L <= 0:
                        break
                    X[i, idx, dst_start:end] = X[i, idx, start:start + L]
        elif ftype == "clock_drift":
            W = X.shape[2]
            ppm = float(f.get("ppm", 200.0))
            jitter_sec = float(f.get("jitter_sec", 0.0))
            fs_est = W / 4.0
            for i in np.flatnonzero(hit):
                drift = ppm * 1e-6 * (rng.rand() * 2 - 1)
                t = np.arange(W) / fs_est
                t_warped = t * (1.0 + drift)
                if jitter_sec > 0:
                    t_warped = t_warped + rng.normal(0, jitter_sec, size=W)
                t_warped = np.clip(t_warped, 0, t[-1])
                for c in idx:
                    X[i, c] = np.interp(t_warped, t, X[i, c]).astype(np.float32)
        elif ftype == "rate_collapse":
            W = X.shape[2]
            for i in np.flatnonzero(hit):
                start = max(1, int(rng.rand() * W * float(f.get("before_frac", 0.5))))
                X[i, idx, start:] = X[i, idx, start - 1:start]
    return X, hit_all
