import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import resolve_config, run_id
from .data import build_windowed_dataset, get_adapter, get_splits
from .data.faults import apply_faults
from .data.torch_dataset import WindowDataset
from .metrics import compute_metrics, softmax
from .models import build_model


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_cfg):
    if device_cfg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_cfg


def _subject_mask(subjects, names, adapter_subjects):
    idx = {s: i for i, s in enumerate(adapter_subjects)}
    wanted = {idx[s] for s in names}
    return np.isin(subjects, list(wanted))


@torch.no_grad()
def predict_logits(model, loader, device, mc_dropout=False, mc_samples=1):
    model.eval()
    if mc_dropout:
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.train()
    all_logits = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        if mc_dropout:
            acc = None
            for _ in range(mc_samples):
                out = model(x)
                acc = out if acc is None else acc + out
            all_logits.append((acc / mc_samples).cpu())
        else:
            all_logits.append(model(x).cpu())
    return torch.cat(all_logits, dim=0).numpy()


def evaluate_split(model, loader, device, y_true, label_names, mc_dropout, mc_samples):
    logits = predict_logits(model, loader, device, mc_dropout, mc_samples)
    return compute_metrics(y_true, logits, label_names), logits


def train_one(cfg):
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    tcfg = cfg["train"]
    dcfg = cfg["data"]

    adapter = get_adapter(dcfg["dataset"], dcfg["data_root"])
    label_map = adapter.label_map()
    label_names = [label_map[i] for i in sorted(label_map)]
    num_classes = len(label_names)

    X, y, subjects, meta = build_windowed_dataset(cfg)
    splits = get_splits(cfg, adapter)
    split_name = cfg.get("split_name")
    split = next((s for s in splits if s["name"] == split_name), None)
    if split is None:
        if split_name is None and len(splits) == 1:
            split = splits[0]
        else:
            raise KeyError(f"split '{split_name}' not found in strategy '{dcfg.get('split_strategy')}'")

    adapter_subjects = adapter.subjects()
    train_mask = _subject_mask(subjects, split["train"], adapter_subjects)
    val_mask = _subject_mask(subjects, split["val"], adapter_subjects)
    test_mask = _subject_mask(subjects, split["test"], adapter_subjects)

    faults = dcfg.get("faults") or []
    if isinstance(faults, dict):
        faults = [faults]
    fault_seed = cfg.get("seed", 42)
    X_full = X
    fault_hit = np.zeros(X.shape[0], dtype=bool)
    if faults:
        apply_to = set(dcfg.get("faults_apply_to", ["test"]))
        X = X_full.copy()
        if "test" in apply_to:
            X[test_mask], hit = apply_faults(X_full[test_mask], meta["channels"], faults, fault_seed)
            fault_hit[test_mask] = hit
        if "train" in apply_to:
            X[train_mask], _ = apply_faults(X_full[train_mask], meta["channels"], faults, fault_seed + 1)
        if "val" in apply_to:
            X[val_mask], _ = apply_faults(X_full[val_mask], meta["channels"], faults, fault_seed + 2)

    train_ds = WindowDataset(X[train_mask], y[train_mask])
    val_ds = WindowDataset(X[val_mask], y[val_mask])
    test_ds = WindowDataset(X[test_mask], y[test_mask])

    batch_size = int(tcfg.get("batch_size", 256))
    num_workers = int(tcfg.get("num_workers", 4))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    model_kwargs = dict(tcfg.get("model_kwargs", {}))
    if tcfg["model"].startswith("whar:"):
        model_kwargs.setdefault("window_length", int(X.shape[2]))
    model = build_model(tcfg["model"], num_channels=X.shape[1], num_classes=num_classes, **model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg.get("lr", 1e-3)), weight_decay=float(tcfg.get("weight_decay", 1e-4)))
    epochs = int(tcfg.get("epochs", 50))
    patience = int(tcfg.get("patience", 10))
    use_amp = bool(tcfg.get("amp", False)) and device == "cuda"
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    class_weight = None
    if tcfg.get("class_weight", False):
        counts = np.bincount(y[train_mask], minlength=num_classes).astype(np.float64)
        w = counts.sum() / (num_classes * np.maximum(counts, 1))
        class_weight = torch.tensor(w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val = -1.0
    best_state = None
    bad_epochs = 0
    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        nb = 0
        for xb, yb in tqdm(train_loader, desc=f"epoch {epoch+1}/{epochs}", leave=False):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += loss.item()
            nb += 1
        scheduler.step()
        val_metrics, _ = evaluate_split(model, val_loader, device, y[val_mask], label_names, mc_dropout=False, mc_samples=1)
        history.append({"epoch": epoch + 1, "train_loss": total_loss / max(nb, 1), "val_macro_f1": val_metrics["macro_f1"]})
        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)

    mc_dropout = bool(tcfg.get("mc_dropout", False))
    mc_samples = int(tcfg.get("mc_samples", 20))
    test_metrics, test_logits = evaluate_split(model, test_loader, device, y[test_mask], label_names, mc_dropout, mc_samples)
    val_metrics, _ = evaluate_split(model, val_loader, device, y[val_mask], label_names, mc_dropout=False, mc_samples=1)

    rid = run_id(cfg)
    out_dir = os.path.join(cfg.get("results_dir", "results"), "runs", rid)
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(os.path.join(out_dir, "metrics.json")):
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2, default=str)
        with open(os.path.join(out_dir, "history.jsonl"), "w") as f:
            for h in history:
                f.write(json.dumps(h) + "\n")
        torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
        np.savez_compressed(
            os.path.join(out_dir, "predictions.npz"),
            logits=test_logits,
            y_true=y[test_mask],
            subjects=subjects[test_mask],
            fault_hit=fault_hit[test_mask],
        )
        result = {
            "run_id": rid,
            "split": split["name"],
            "train_subjects": split["train"],
            "val_subjects": split["val"],
            "test_subjects": split["test"],
            "model": tcfg["model"],
            "sensor_config": dcfg["sensor_config"] if isinstance(dcfg["sensor_config"], str) else "custom",
            "faults": faults,
            "rate_hz": dcfg["rate_hz"],
            "seed": cfg.get("seed", 42),
            "val": val_metrics,
            "test": test_metrics,
            "n_train": int(train_mask.sum()),
            "n_val": int(val_mask.sum()),
            "n_test": int(test_mask.sum()),
            "label_names": label_names,
        }
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(result, f, indent=2, default=str)
    else:
        with open(os.path.join(out_dir, "metrics.json")) as f:
            result = json.load(f)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--set", action="append", default=[], help="dotted.key=value overrides")
    args = ap.parse_args()
    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        overrides[k] = v
    if args.split:
        overrides["split_name"] = args.split
    cfg = resolve_config(args.config, overrides)
    t0 = time.time()
    result = train_one(cfg)
    result["wall_time_sec"] = time.time() - t0
    print(json.dumps({k: result[k] for k in ["run_id", "split", "model", "sensor_config", "rate_hz"]}, default=str))
    print(json.dumps({"val_macro_f1": result["val"]["macro_f1"], "test_macro_f1": result["test"]["macro_f1"], "test_entropy": result["test"]["entropy"], "test_ece": result["test"]["ece"]}, indent=2))


if __name__ == "__main__":
    main()
