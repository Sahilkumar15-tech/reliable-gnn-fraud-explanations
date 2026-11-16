"""
Evaluation & Hypothesis Testing Module.
Computes predictive fraud metrics, threshold optimization, and non-parametric statistical tests.
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    auc,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    balanced_accuracy_score
)


def optimize_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    metric: str = "f1",
    search: str = "exact",
) -> Tuple[float, float]:
    """
    Maximise validation F1/MCC over every attainable binary prediction.

    ``search="legacy_grid"`` reproduces the historical 0.05..0.95 protocol.
    Exact search is a NEW protocol: do not silently relabel old experiments.
    Ties choose the smallest threshold deterministically. Test data must never
    be passed to this function.
    """
    y_true, y_probs = _validate_binary_inputs(y_true, y_probs)
    if metric not in {"f1", "mcc"}:
        raise ValueError("metric must be 'f1' or 'mcc'")
    if search not in {"exact", "legacy_grid"}:
        raise ValueError("search must be 'exact' or 'legacy_grid'")
    if search == "exact":
        order = np.argsort(-y_probs, kind="stable")
        probs, labels = y_probs[order], y_true[order]
        ends = np.r_[np.flatnonzero(np.diff(probs)), len(probs) - 1]
        tp = np.cumsum(labels, dtype=float)[ends]
        fp = (ends + 1) - tp
        fn = float(labels.sum()) - tp
        tn = float(len(labels) - labels.sum()) - fp
        if metric == "f1":
            denom = 2 * tp + fp + fn
            scores = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
        else:
            denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            scores = np.divide(tp * tn - fp * fn, denom,
                               out=np.zeros_like(tp), where=denom > 0)
        thresholds = probs[ends]
        # An all-negative prediction is also attainable, including when max p=1.
        thresholds = np.r_[thresholds, np.nextafter(probs[0], np.inf)]
        scores = np.r_[scores, 0.0]
        best = np.max(scores)
        chosen = np.flatnonzero(scores == best)
        idx = chosen[np.argmin(thresholds[chosen])]
        return float(thresholds[idx]), float(scores[idx])

    thresholds = np.linspace(0.05, 0.95, 91)
    best_thresh = 0.5
    best_score = -1.0
    
    for th in thresholds:
        preds = (y_probs >= th).astype(int)
        if metric == "f1":
            score = f1_score(y_true, preds, pos_label=1, zero_division=0)
        elif metric == "mcc":
            score = matthews_corrcoef(y_true, preds)
        else:
            score = f1_score(y_true, preds, pos_label=1, zero_division=0)
            
        if score > best_score:
            best_score = float(score)
            best_thresh = float(th)
            
    return best_thresh, best_score


def _validate_binary_inputs(y_true, y_probs):
    labels = np.asarray(y_true)
    probs = np.asarray(y_probs, dtype=float)
    if labels.ndim != 1 or probs.ndim != 1 or len(labels) == 0:
        raise ValueError("Expected nonempty one-dimensional labels and probabilities")
    if len(labels) != len(probs) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary and aligned with probabilities")
    if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
        raise ValueError("Probabilities must be finite and within [0, 1]")
    return labels.astype(int), probs


def compute_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Calculate full suite of classification and fraud detection metrics.
    """
    y_true, y_probs = _validate_binary_inputs(y_true, y_probs)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    preds = (y_probs >= threshold).astype(int)
    
    prec = precision_score(y_true, preds, pos_label=1, zero_division=0)
    rec = recall_score(y_true, preds, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, preds, pos_label=1, zero_division=0)
    mcc = matthews_corrcoef(y_true, preds)
    bal_acc = balanced_accuracy_score(y_true, preds)
    
    # PR-AUC
    p_curve, r_curve, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(r_curve, p_curve)
    
    # ROC-AUC
    roc_auc = roc_auc_score(y_true, y_probs) if len(np.unique(y_true)) > 1 else np.nan
    if not np.any(y_true == 1):
        pr_auc = np.nan  # No positive class: not evidence of ranking quality.
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "mcc": float(mcc),
        "balanced_accuracy": float(bal_acc),
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "total": len(y_true)
    }


def run_statistical_tests(
    scores_c0: List[float],
    scores_c1: List[float],
    scores_c2: List[float]
) -> Dict[str, Any]:
    """
    Conduct omnibus Friedman Chi-Square test and pairwise Wilcoxon signed-rank tests.
    """
    arrays = [np.asarray(s, dtype=float) for s in (scores_c0, scores_c1, scores_c2)]
    if any(a.ndim != 1 or len(a) < 3 for a in arrays):
        raise ValueError("At least three paired finite observations per condition are required")
    if len({len(a) for a in arrays}) != 1 or not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Paired conditions must have equal length and no NaN/Inf")
    scores_c0, scores_c1, scores_c2 = arrays
    if np.all(arrays[0] == arrays[1]) and np.all(arrays[0] == arrays[2]):
        f_stat, f_p = 0.0, 1.0
    else:
        f_stat, f_p = friedmanchisquare(*arrays)
        
    def safe_w(a, b):
        diff = np.array(a) - np.array(b)
        if np.all(diff == 0):
            return 0.0, 1.0
        stat, p = wilcoxon(a, b, alternative="two-sided", method="auto")
        return float(stat), float(p)
            
    stat_01, p_01 = safe_w(scores_c0, scores_c1)
    stat_02, p_02 = safe_w(scores_c0, scores_c2)
    stat_12, p_12 = safe_w(scores_c1, scores_c2)
    
    adjusted = holm_adjust([p_01, p_02, p_12])
    result = {
        "friedman": {"statistic": float(f_stat), "p_value": float(f_p)},
        "pairwise": {
            "C0_vs_C1": {"stat": stat_01, "p_value": p_01},
            "C0_vs_C2": {"stat": stat_02, "p_value": p_02},
            "C1_vs_C2": {"stat": stat_12, "p_value": p_12}
        }
    }
    for (name, row), adj, (a, b) in zip(
        result["pairwise"].items(), adjusted,
        [(scores_c0, scores_c1), (scores_c0, scores_c2), (scores_c1, scores_c2)]
    ):
        diff = a - b
        row.update(p_holm=float(adj), significant=bool(adj < 0.05),
                   n_total=len(a), n_effective=int(np.count_nonzero(diff)),
                   median_difference=float(np.median(diff)),
                   difference_direction=name.replace("_vs_", " minus "))
    result["method"] = "two-sided Wilcoxon auto; Holm over three pairs; paired inputs"
    return result


def holm_adjust(p_values):
    """Holm family-wise correction, returned in original hypothesis order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected nonempty finite p-values in [0, 1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty_like(p)
    result[order] = adjusted
    return result
