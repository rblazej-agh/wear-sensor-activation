import argparse
import csv
import json
import os

import yaml

from .config import expand_grid, resolve_config, run_id
from .data import get_adapter
from .train import train_one


def fault_label(faults):
    if not faults:
        return "clean"
    if isinstance(faults, dict):
        faults = [faults]
    parts = []
    for f in faults:
        locs = "+".join(f.get("locations", []))
        extra = f.get("window_prob", f.get("prob", f.get("sigma", f.get("value", f.get("factor", "")))))
        parts.append(f"{f['type']}:{locs}@{extra}")
    return ";".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        overrides[k] = v
    base = resolve_config(args.config, overrides)
    grid = base.pop("grid", {})
    runs = expand_grid(base, grid)

    from .data.windowing import get_splits
    adapter = get_adapter(base["data"]["dataset"], base["data"]["data_root"])

    results_dir = base.get("results_dir", "results")
    os.makedirs(results_dir, exist_ok=True)
    summary_path = os.path.join(results_dir, "summary.csv")
    fieldnames = ["run_id", "split", "model", "sensor_config", "rate_hz", "seed", "epochs",
                  "val_macro_f1", "test_macro_f1", "test_weighted_f1", "test_accuracy",
                  "test_nll", "test_ece", "test_entropy", "test_mean_confidence", "n_test", "fault"]
    existing = set()
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            existing = {r["run_id"] for r in csv.DictReader(f)}

    done = 0
    for cfg in runs:
        for split in get_splits(cfg, adapter):
            cfg["split_name"] = split["name"]
            rid = run_id(cfg)
            metrics_path = os.path.join(results_dir, "runs", rid, "metrics.json")
            if os.path.exists(metrics_path) and not args.force and rid in existing:
                print(f"skip {rid} ({cfg['train']['model']} {split['name']})")
                continue
            print(f"run {rid} model={cfg['train']['model']} split={split['name']} sensors={cfg['data']['sensor_config']} rate={cfg['data']['rate_hz']} seed={cfg.get('seed')}")
            try:
                result = train_one(cfg)
            except Exception as e:
                print(f"FAILED {rid} ({cfg['train']['model']} {split['name']} fault={cfg['data'].get('faults')}): {type(e).__name__}: {e}")
                continue
            row = {
                "run_id": rid,
                "split": result["split"],
                "model": result["model"],
                "sensor_config": result["sensor_config"],
                "rate_hz": result["rate_hz"],
                "seed": result["seed"],
                "epochs": base["train"].get("epochs"),
                "val_macro_f1": result["val"]["macro_f1"],
                "test_macro_f1": result["test"]["macro_f1"],
                "test_weighted_f1": result["test"]["weighted_f1"],
                "test_accuracy": result["test"]["accuracy"],
                "test_nll": result["test"]["nll"],
                "test_ece": result["test"]["ece"],
                "test_entropy": result["test"]["entropy"],
                "test_mean_confidence": result["test"]["mean_confidence"],
                "n_test": result["n_test"],
                "fault": fault_label(cfg["data"].get("faults")),
            }
            write_header = not os.path.exists(summary_path)
            with open(summary_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                if write_header:
                    w.writeheader()
                w.writerow(row)
            done += 1
            if args.max_runs and done >= args.max_runs:
                return


if __name__ == "__main__":
    main()
