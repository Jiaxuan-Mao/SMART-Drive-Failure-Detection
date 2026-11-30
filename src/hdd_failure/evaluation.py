"""Metrics for rare failures without changing the held-out population."""

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def compute_metrics(y_true, predictions, scores):
    y = np.asarray(y_true)
    pred = np.asarray(predictions)
    scores = np.asarray(scores, dtype=float)
    if not (y.ndim == pred.ndim == scores.ndim == 1 and len(y) == len(pred) == len(scores)) or not len(y):
        raise ValueError("Labels, predictions and scores must be nonempty aligned vectors.")
    if not np.isfinite(scores).all():
        raise ValueError("Prediction scores must be finite.")
    if not np.isin(y, [0, 1]).all() or not np.isin(pred, [0, 1]).all():
        raise ValueError("Labels and predictions must contain only zero and one.")
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    two_classes = len(np.unique(y)) == 2
    return {
        "rows": len(y), "failure_rows": int(y.sum()), "prevalence": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)) if two_classes else None,
        "average_precision": float(average_precision_score(y, scores)) if two_classes else None,
        "false_positive_rate": fp / (tn + fp) if tn + fp else None,
        "false_alerts_per_1000_normal_drive_days": 1000 * fp / (tn + fp) if tn + fp else None,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_order": [["TN", "FP"], ["FN", "TP"]],
        "undefined_ranking_metrics_reason": None if two_classes else "Test set has one class",
    }


def plot_evaluation(y_true, results, path):
    """Export PR and ROC curves; scores need not be calibrated probabilities."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    y = np.asarray(y_true)
    if len(np.unique(y)) < 2:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for name, values in results.items():
        scores = values["scores"]
        precision, recall, _ = precision_recall_curve(y, scores)
        fpr, tpr, _ = roc_curve(y, scores)
        axes[0].plot(recall, precision, label=name)
        axes[1].plot(fpr, tpr, label=name)
    axes[0].axhline(y.mean(), linestyle="--", color="gray", label="Test prevalence")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random ranking")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall on held-out snapshots")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC on held-out snapshots")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True
