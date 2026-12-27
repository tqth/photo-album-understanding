import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def decide(prob, task):
    """Binary labels. multi: at most the 2 best labels >= 0.5, and always at least one."""
    order = np.argsort(-prob, axis=1)
    out = np.zeros(prob.shape, dtype=int)
    rows = np.arange(len(prob))
    out[rows, order[:, 0]] = 1
    if task == "multi":
        second = order[:, 1]
        out[rows, second] = prob[rows, second] >= 0.5
    return out


def mean_average_precision(y, prob):
    """Macro mAP over the classes that occur in y."""
    present = y.sum(axis=0) > 0
    return float(average_precision_score(y[:, present], prob[:, present], average="macro"))


def classification(y, prob, task):
    y = y.astype(int)
    pred = decide(prob, task)
    average = "macro" if task == "multi" else "weighted"
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average=average, zero_division=0)
    return {
        # multi: at least one predicted label is correct, as in the paper
        "accuracy": float((pred & y).any(axis=1).mean()),
        "exact_match": float((pred == y).all(axis=1).mean()),
        "mAP": mean_average_precision(y, prob),
        "precision": float(p), "recall": float(r), "f1": float(f1),
    }
