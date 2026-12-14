"""Patient-equal classification and calibration metrics for E08."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def metrics(labels, probabilities, threshold=0.5):
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if (y.shape != p.shape or not len(y) or not np.isin(y, [0, 1]).all()
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("invalid case probabilities or labels")
    predicted = p >= threshold
    tp = int((predicted & (y == 1)).sum())
    fp = int((predicted & (y == 0)).sum())
    tn = int((~predicted & (y == 0)).sum())
    fn = int((~predicted & (y == 1)).sum())
    bins = np.minimum(9, np.floor(10 * p).astype(int))
    ece = sum(float((bins == i).mean() * abs(p[bins == i].mean() - y[bins == i].mean()))
              for i in set(bins))
    return {
        "n": len(y), "auroc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
        "acc": (tp + tn) / len(y), "sen": tp / (tp + fn) if tp + fn else None,
        "spe": tn / (tn + fp) if tn + fp else None, "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "auprc": float(average_precision_score(y, p)) if tp + fn else None,
        "brier": float(np.mean(np.square(y - p))), "logloss": float(log_loss(y, p, labels=[0, 1])),
        "ece": ece, "tn": tn, "fp": fp, "fn": fn, "tp": tp, "threshold": threshold,
        "probability_quantiles": {str(v): np.quantile(p[y == v], [0.1, 0.5, 0.9]).tolist()
                                  for v in set(y)},
    }


def score(metrics):
    return (0.60 * metrics["auroc"] + 0.15 * metrics["acc"] +
            0.15 * metrics["f1"] + 0.10 * min(metrics["sen"], metrics["spe"]))
