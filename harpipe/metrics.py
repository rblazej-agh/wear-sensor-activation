import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predictive_entropy(probs):
    return float(-(probs * np.log(probs + 1e-12)).sum(axis=1).mean())


def expected_calibration_error(y_true, probs, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_metrics(y_true, logits, label_names=None):
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    n_classes = logits.shape[1]
    per_class = f1_score(y_true, pred, labels=np.arange(n_classes), average=None, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "nll": float(-np.log(probs[np.arange(len(y_true)), y_true] + 1e-12).mean()),
        "ece": expected_calibration_error(y_true, probs),
        "entropy": predictive_entropy(probs),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "confidence_margin": float((np.sort(probs, axis=1)[:, -1] - np.sort(probs, axis=1)[:, -2]).mean()),
    }
    if label_names is not None:
        metrics["per_class_f1"] = {label_names[i]: float(per_class[i]) for i in range(n_classes)}
    metrics["confusion_matrix"] = confusion_matrix(y_true, pred, labels=np.arange(n_classes)).tolist()
    return metrics
