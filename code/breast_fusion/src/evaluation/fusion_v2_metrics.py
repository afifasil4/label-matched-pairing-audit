"""Evaluation metrics used by train_fusion_v2.py.

The six functions below are copied from a larger metrics module of the project, which is not part of this
release; only the functions that train_fusion_v2.py imports (and the one helper they call) are included.
ece_full() bins the confidence of the predicted class, max(p, 1 - p), in equal bins on [0, 1].
aurc() uses numpy.trapezoid, which requires NumPy 2.0 or later.
tests/test_fusion_v2_metrics.py compares the functions with expected values derived by hand.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def brier_score(y_true, y_score):
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    return float(np.mean((y_score - y_true) ** 2))


def ece_full(y_true, y_score, n_bins=15):
    """ECE with the confidence of the predicted class, in equal bins on [0, 1]."""
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    conf = np.maximum(y_score, 1 - y_score)
    pred = (y_score >= 0.5).astype(int)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            ece += m.sum() / len(y_true) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def risk_coverage_curve(y_true, y_score, uncertainty, threshold=0.5):
    """Sort by ascending uncertainty; sweep coverage from low (1/n) to 1.

    Returns (coverages, risks) where risk = error rate on the retained set.
    """
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    unc = np.asarray(uncertainty)
    order = np.argsort(unc)                     # most confident first
    y_true, y_score = y_true[order], y_score[order]
    err = ((y_score >= threshold).astype(int) != y_true).astype(float)
    n = len(y_true)
    coverages, risks = [], []
    for k in range(1, n + 1):
        coverages.append(k / n)
        risks.append(err[:k].mean())
    return np.array(coverages), np.array(risks)


def aurc(y_true, y_score, uncertainty, threshold=0.5):
    """Area under the risk-coverage curve (lower is better)."""
    cov, risk = risk_coverage_curve(y_true, y_score, uncertainty, threshold)
    return float(np.trapezoid(risk, cov))


def net_benefit(y_true, y_score, thresholds=None):
    """Net benefit across risk thresholds vs treat-all / treat-none.

    NB(pt) = TP/n - FP/n * (pt/(1-pt)).
    Returns (thresholds, nb_model, nb_all).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    prev = y_true.mean()
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
    nb_model, nb_all = [], []
    for pt in thresholds:
        pred = (y_score >= pt).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        w = pt / (1 - pt)
        nb_model.append(tp / n - (fp / n) * w)
        nb_all.append(prev - (1 - prev) * w)     # treat-all
    return thresholds, np.array(nb_model), np.array(nb_all)


def bootstrap_auroc_ci(y_true, y_score, n_boot=2000, alpha=0.05, seed=2026):
    """Stratified bootstrap CI for AUROC."""
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    pos = np.where(y_true == 1)[0]; neg = np.where(y_true == 0)[0]
    aucs = []
    for _ in range(n_boot):
        p = rng.choice(pos, len(pos), replace=True)
        n = rng.choice(neg, len(neg), replace=True)
        idx = np.concatenate([p, n])
        try:
            aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
        except ValueError:
            continue
    aucs = np.array(aucs)
    return (float(roc_auc_score(y_true, y_score)),
            float(np.percentile(aucs, 100 * alpha / 2)),
            float(np.percentile(aucs, 100 * (1 - alpha / 2))))
