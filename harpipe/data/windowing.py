import hashlib
import json
import os

import numpy as np

from .adapters import get_adapter, resolve_channels


def make_windows(X, y, fs, window_sec, stride_sec, min_label_frac):
    n = X.shape[1]
    W = int(round(window_sec * fs))
    S = max(1, int(round(stride_sec * fs)))
    if W <= 0 or n < W:
        return np.empty((0, X.shape[0], W), dtype=np.float32), np.empty(0, dtype=np.int64)
    xs, ys = [], []
    for start in range(0, n - W + 1, S):
        seg = y[start:start + W]
        labeled = seg >= 0
        if labeled.mean() < min_label_frac:
            continue
        vals, counts = np.unique(seg[labeled], return_counts=True)
        xs.append(X[:, start:start + W])
        ys.append(vals[np.argmax(counts)])
    if not xs:
        return np.empty((0, X.shape[0], W), dtype=np.float32), np.empty(0, dtype=np.int64)
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


def _cache_key(data_root, dataset, channels, rate_hz, window_sec, stride_sec, min_label_frac):
    s = json.dumps(["v2", data_root, dataset, channels, rate_hz, window_sec, stride_sec, min_label_frac], default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def build_windowed_dataset(cfg):
    d = cfg["data"]
    adapter = get_adapter(d["dataset"], d["data_root"])
    channels = resolve_channels(d["sensor_config"])
    rate = float(d["rate_hz"])
    window_sec = float(d["window_sec"])
    stride_sec = float(d["stride_sec"])
    min_label_frac = float(d.get("min_label_frac", 0.5))
    cache_dir = d.get("cache_dir", "cache")
    os.makedirs(cache_dir, exist_ok=True)
    key = _cache_key(d["data_root"], d["dataset"], channels, rate, window_sec, stride_sec, min_label_frac)
    cache_file = os.path.join(cache_dir, f"windows_{d['dataset']}_{key}.npz")
    meta_file = os.path.join(cache_dir, f"windows_{d['dataset']}_{key}.json")
    if os.path.exists(cache_file):
        z = np.load(cache_file, allow_pickle=False)
        with open(meta_file) as f:
            meta = json.load(f)
        return z["X"], z["y"], z["subjects"], meta
    Xs, ys, ss = [], [], []
    for sbj in adapter.subjects():
        X, y, fs = adapter.load_subject(sbj, channels, rate)
        Xw, yw = make_windows(X, y, fs, window_sec, stride_sec, min_label_frac)
        if len(yw) == 0:
            continue
        Xs.append(Xw)
        ys.append(yw)
        ss.append(np.full(len(yw), adapter.subjects().index(sbj), dtype=np.int64))
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    subjects = np.concatenate(ss, axis=0)
    meta = {
        "dataset": d["dataset"],
        "channels": channels,
        "rate_hz": rate,
        "window_sec": window_sec,
        "stride_sec": stride_sec,
        "min_label_frac": min_label_frac,
        "label_map": adapter.label_map(),
        "subjects": adapter.subjects(),
        "n_windows": int(len(y)),
    }
    np.savez_compressed(cache_file, X=X, y=y, subjects=subjects)
    with open(meta_file, "w") as f:
        json.dump(meta, f)
    return X, y, subjects, meta


def get_splits(cfg, adapter):
    d = cfg["data"]
    strategy = d.get("split_strategy", "loso")
    split_ids = d.get("splits")
    if strategy == "loso":
        return adapter.loso_splits(split_ids)
    if strategy in ("testset", "official"):
        return adapter.testset_splits()
    if strategy == "fewshot":
        return adapter.fewshot_splits(d.get("fewshot_k", 1))
    if strategy == "fixed":
        return adapter.fixed_split(seed=cfg.get("seed", 42))
    raise KeyError(f"unknown split_strategy '{strategy}'")
