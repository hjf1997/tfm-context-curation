"""Metrics of one prediction. The positive class is label 0 (the smaller class of every dataset), scored by
the predicted probability of label 0. Accuracy and balanced accuracy use the 0.5 cut-off (argmax)."""
import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score


def compute_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    p0 = proba[:, 0]
    pos = (np.asarray(y_true) == 0).astype(int)
    pred = (p0 >= 0.5).astype(int)
    return {"roc_auc": float(roc_auc_score(pos, p0)),
            "pr_auc": float(average_precision_score(pos, p0)),
            "accuracy": float((pred == pos).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(pos, pred))}
