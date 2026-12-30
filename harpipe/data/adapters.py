import glob
import json
import os

import numpy as np
import pandas as pd

LOCATION_CHANNELS = {
    "ra": ["right_arm_acc_x", "right_arm_acc_y", "right_arm_acc_z"],
    "rl": ["right_leg_acc_x", "right_leg_acc_y", "right_leg_acc_z"],
    "ll": ["left_leg_acc_x", "left_leg_acc_y", "left_leg_acc_z"],
    "la": ["left_arm_acc_x", "left_arm_acc_y", "left_arm_acc_z"],
}


def _build_sensor_configs():
    from itertools import combinations
    configs = {}
    locs = list(LOCATION_CHANNELS)
    for r in range(1, len(locs) + 1):
        for combo in combinations(locs, r):
            name = "+".join(combo)
            channels = [c for loc in combo for c in LOCATION_CHANNELS[loc]]
            configs[name] = channels
    configs["wrist"] = list(LOCATION_CHANNELS["ra"])
    configs["leg"] = list(LOCATION_CHANNELS["rl"])
    configs["left_wrist"] = list(LOCATION_CHANNELS["la"])
    configs["left_leg"] = list(LOCATION_CHANNELS["ll"])
    configs["armleg"] = configs["ra+rl"]
    configs["all"] = configs["ra+rl+ll+la"]
    return configs


SENSOR_CONFIGS = _build_sensor_configs()

NATIVE_RATE_DIR = "50hz"
ANNOTATION_FPS = 30


def resolve_channels(sensor_config):
    if isinstance(sensor_config, str):
        if sensor_config in SENSOR_CONFIGS:
            return list(SENSOR_CONFIGS[sensor_config])
        raise KeyError(f"unknown sensor_config '{sensor_config}', known: {sorted(SENSOR_CONFIGS)}")
    return list(sensor_config)


def resample(X, fs_in, fs_out):
    if fs_out == fs_in:
        return X
    n_in = X.shape[1]
    duration = n_in / fs_in
    n_out = max(1, int(round(duration * fs_out)))
    ratio = fs_in / fs_out
    if abs(ratio - round(ratio)) < 1e-6 and round(ratio) >= 1:
        k = int(round(ratio))
        n_trim = (n_in // k) * k
        return X[:, :n_trim].reshape(X.shape[0], n_trim // k, k).mean(axis=2)
    t_in = np.arange(n_in) / fs_in
    t_out = np.arange(n_out) / fs_out
    out = np.empty((X.shape[0], n_out), dtype=np.float32)
    for c in range(X.shape[0]):
        out[c] = np.interp(t_out, t_in, X[c])
    return out.astype(np.float32)


class WearAdapter:
    name = "wear"

    def __init__(self, root):
        self.root = root
        self.raw_dir = os.path.join(root, "raw", "inertial", NATIVE_RATE_DIR)
        self.ann_dir = os.path.join(root, "annotations", str(ANNOTATION_FPS) + "fps")
        self._subjects = sorted(
            os.path.splitext(os.path.basename(p))[0]
            for p in glob.glob(os.path.join(self.raw_dir, "sbj_*.csv"))
        )
        self._durations = self._load_durations()
        self._label_map = self._load_label_map()

    def _all_annotation_files(self):
        fps60 = os.path.join(self.root, "annotations", "60fps")
        files = sorted(glob.glob(os.path.join(self.ann_dir, "wear_split_*.json")))
        if os.path.isdir(fps60):
            files += sorted(glob.glob(os.path.join(fps60, "wear_test_*.json")))
        return files

    def _load_durations(self):
        durations = {}
        for p in self._all_annotation_files():
            with open(p) as f:
                d = json.load(f)
            for sbj, info in d.get("database", {}).items():
                durations.setdefault(sbj, info.get("duration"))
        return durations

    def _load_label_map(self):
        label_map = {}
        for p in self._all_annotation_files():
            with open(p) as f:
                d = json.load(f)
            for sbj, info in d.get("database", {}).items():
                for ann in info.get("annotations", []):
                    label_map[ann["label_id"]] = ann["label"]
        return dict(sorted(label_map.items()))

    def subjects(self):
        return list(self._subjects)

    def label_map(self):
        return dict(self._label_map)

    def native_fs(self, sbj):
        csv = os.path.join(self.raw_dir, sbj + ".csv")
        n = sum(1 for _ in open(csv)) - 1
        dur = self._durations.get(sbj)
        if dur:
            return n / dur
        return float(NATIVE_RATE_DIR.replace("hz", ""))

    def load_subject(self, sbj, channels, rate_hz):
        csv = os.path.join(self.raw_dir, sbj + ".csv")
        df = pd.read_csv(csv, usecols=["sbj_id"] + channels)
        X = df[channels].to_numpy(dtype=np.float32).T
        for c in range(X.shape[0]):
            valid = ~np.isnan(X[c])
            if valid.sum() < 2:
                X[c] = 0.0
                continue
            X[c] = np.interp(np.arange(X.shape[1]), np.flatnonzero(valid), X[c, valid])
        fs_in = self.native_fs(sbj)
        X = resample(X, fs_in, float(rate_hz))
        fs = float(rate_hz)
        n = X.shape[1]
        y = np.full(n, -1, dtype=np.int64)
        for p in self._all_annotation_files():
            with open(p) as f:
                d = json.load(f)
            info = d.get("database", {}).get(sbj)
            if info is None:
                continue
            for ann in info.get("annotations", []):
                t0, t1 = ann["segment"][0], ann["segment"][1]
                i0 = int(round(t0 * fs))
                i1 = int(round(t1 * fs))
                i0 = max(0, min(i0, n))
                i1 = max(i0, min(i1, n))
                y[i0:i1] = ann["label_id"]
            break
        return X, y, fs

    def split_files(self):
        return sorted(glob.glob(os.path.join(self.ann_dir, "wear_split_*.json")))

    def loso_splits(self, split_ids=None):
        splits = []
        files = self.split_files()
        if split_ids is not None:
            files = [f for f in files if _split_index(f) in set(split_ids)]
        for f in files:
            idx = _split_index(f)
            with open(f) as fh:
                d = json.load(fh)
            db = d.get("database", {})
            test = sorted(s for s, i in db.items() if i.get("subset") == "Validation")
            train_pool = sorted(s for s, i in db.items() if i.get("subset") == "Training")
            if not test or not train_pool:
                continue
            val = [train_pool[(idx - 1) % len(train_pool)]]
            train = [s for s in train_pool if s not in val]
            splits.append({
                "name": f"loso_{idx}",
                "index": idx,
                "train": train,
                "val": val,
                "test": test,
            })
        return splits

    def testset_splits(self):
        fps60 = os.path.join(self.root, "annotations", "60fps")
        with open(os.path.join(self.ann_dir, "wear_split_1.json")) as f:
            d = json.load(f)
        db = d.get("database", {})
        train = sorted(s for s, i in db.items() if i.get("subset") == "Training")
        val = sorted(s for s, i in db.items() if i.get("subset") == "Validation")
        test = []
        if os.path.isdir(fps60):
            for p in sorted(glob.glob(os.path.join(fps60, "wear_test_split_*.json"))):
                with open(p) as f:
                    td = json.load(f)
                for s, i in td.get("database", {}).items():
                    if i.get("subset") == "Validation" and s not in db:
                        test.append(s)
        test = sorted(set(test))
        return [{"name": "testset", "index": 0, "train": train, "val": val, "test": test}]

    def official_splits(self):
        return self.testset_splits()

    def fewshot_splits(self, k):
        with open(os.path.join(self.ann_dir, "wear_split_1.json")) as f:
            d = json.load(f)
        db = d.get("database", {})
        pool = sorted((s for s, i in db.items() if i.get("subset") == "Training"),
                      key=lambda s: int(s.split("_")[1]))
        val = sorted(s for s, i in db.items() if i.get("subset") == "Validation")
        test = self.testset_splits()[0]["test"]
        return [{"name": f"fewshot_k{k}", "index": int(k), "train": pool[:int(k)], "val": val, "test": test}]

    def fixed_split(self, seed=42, n_test=3, n_val=3):
        rng = np.random.RandomState(seed)
        subs = np.array(self.subjects())
        rng.shuffle(subs)
        test = sorted(subs[:n_test].tolist())
        val = sorted(subs[n_test:n_test + n_val].tolist())
        train = sorted(subs[n_test + n_val:].tolist())
        return [{"name": "fixed", "index": 0, "train": train, "val": val, "test": test}]


def _split_index(path):
    base = os.path.basename(path)
    return int(base.replace("wear_split_", "").replace(".json", ""))


DATASET_ADAPTERS = {"wear": WearAdapter}


def get_adapter(name, root):
    if name not in DATASET_ADAPTERS:
        raise KeyError(f"unknown dataset '{name}', known: {sorted(DATASET_ADAPTERS)}")
    return DATASET_ADAPTERS[name](root)
