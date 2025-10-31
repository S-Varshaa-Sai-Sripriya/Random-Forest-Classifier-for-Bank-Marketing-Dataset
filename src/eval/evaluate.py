import numpy as np
from typing import Dict, Tuple


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.unique(np.concatenate([y_true, y_pred]))
    label_to_idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((labels.size, labels.size), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm, labels


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    cm, labels = confusion_matrix(y_true, y_pred)
    tp = np.diag(cm).astype(float)
    precision = np.zeros_like(tp)
    recall = np.zeros_like(tp)
    f1 = np.zeros_like(tp)
    for i in range(len(tp)):
        precision[i] = tp[i] / cm[:, i].sum() if cm[:, i].sum() > 0 else 0.0
        recall[i] = tp[i] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0.0
        f1[i] = (2 * precision[i] * recall[i] / (precision[i] + recall[i])) if (precision[i] + recall[i]) > 0 else 0.0
    out = {}
    for i, label in enumerate(labels):
        out[f"precision_label_{label}"] = float(precision[i])
        out[f"recall_label_{label}"] = float(recall[i])
        out[f"f1_label_{label}"] = float(f1[i])
    out.update({
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
    })
    return out


def baseline_majority_accuracy(y_true: np.ndarray) -> float:
    vals, counts = np.unique(y_true, return_counts=True)
    maj = counts.max()
    return float(maj / y_true.size)


def _binary_roc_pr_curves(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # returns fpr, tpr, precision, recall arrays for varying thresholds
    # Assumes binary labels {0,1} and y_score are probabilities for positive class
    desc_sort = np.argsort(-y_score)
    y_true_sorted = y_true[desc_sort]
    y_score_sorted = y_score[desc_sort]
    # thresholds are unique scores
    thresholds = np.unique(y_score_sorted)[::-1]
    tpr = []
    fpr = []
    precision = []
    recall = []
    P = (y_true == 1).sum()
    N = (y_true == 0).sum()
    for thr in thresholds:
        preds = (y_score >= thr).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        tn = int(((preds == 0) & (y_true == 0)).sum())
        tpr.append(tp / P if P > 0 else 0.0)
        fpr.append(fp / N if N > 0 else 0.0)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision.append(prec)
        recall.append(rec)
    return np.array(fpr), np.array(tpr), np.array(precision), np.array(recall)


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # binary ROC AUC via trapezoidal integration on FPR/TPR curve
    fpr, tpr, _, _ = _binary_roc_pr_curves(y_true, y_score)
    # sort by fpr ascending
    order = np.argsort(fpr)
    f = fpr[order]
    t = tpr[order]
    return float(np.trapz(t, f))


def average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # compute precision-recall curve and area under curve (AP)
    _, _, precision, recall = _binary_roc_pr_curves(y_true, y_score)
    # sort by recall ascending
    order = np.argsort(recall)
    r = recall[order]
    p = precision[order]
    # integrate precision w.r.t recall
    return float(np.trapz(p, r))


def stratified_k_fold_indices(y: np.ndarray, k: int = 5, random_state: int | None = None):
    rng = np.random.RandomState(random_state)
    labels, counts = np.unique(y, return_counts=True)
    idx_by_label = {l: np.where(y == l)[0] for l in labels}
    folds = [[] for _ in range(k)]
    for l in labels:
        idxs = idx_by_label[l].copy()
        rng.shuffle(idxs)
        for i, idx in enumerate(idxs):
            folds[i % k].append(idx)
    # produce train/test pairs of indices
    for i in range(k):
        test_idx = np.array(folds[i])
        train_idx = np.array([j for ii in range(k) if ii != i for j in folds[ii]])
        yield train_idx, test_idx
