"""Training script for Random Forest classifier.

Usage:
    python scripts\train.py --data-dir data --n-trees 50 --max-depth 15
"""
import argparse
import os
import pickle
from pprint import pformat

import numpy as np

from src.utils.logging_setup import setup_logging
from src.data.load_data import load_bank_data
from src.data.preprocess import preprocess_bank_df
from src.utils.utils import train_test_split
from src.models.random_forest import RandomForest
from src.eval.evaluate import (
    accuracy,
    per_class_metrics,
    baseline_majority_accuracy,
    roc_auc_score,
    average_precision_score,
    stratified_k_fold_indices,
)
import json
import os


def main(args):
    logger = setup_logging()
    logger.info("Starting training run")

    df = load_bank_data(args.data_dir)
    logger.info(f"Loaded dataframe with shape: {df.shape}")

    X, y, feature_names = preprocess_bank_df(df)
    logger.info(f"Preprocessed to X shape: {X.shape}, y shape: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.random_state)
    logger.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    model = RandomForest(n_trees=args.n_trees, max_depth=args.max_depth, random_state=args.random_state)
    logger.info(f"Training RandomForest with params: {pformat(vars(args))}")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy(y_test, y_pred)
    per_class = per_class_metrics(y_test, y_pred)
    baseline = baseline_majority_accuracy(y_test)

    # if model supports probabilities, compute AUCs
    try:
        y_proba = model.predict_proba(X_test)
        # assume positive class index 1 if present
        if y_proba.shape[1] > 1:
            pos_scores = y_proba[:, 1]
        else:
            pos_scores = y_proba[:, 0]
        roc_auc = roc_auc_score(y_test, pos_scores)
        pr_auc = average_precision_score(y_test, pos_scores)
    except Exception:
        roc_auc = None
        pr_auc = None

    logger.info(f"Accuracy: {acc:.4f}")
    logger.info(f"Baseline (majority) accuracy: {baseline:.4f}")
    logger.info(f"Per-class metrics: {pformat(per_class)}")
    logger.info(f"ROC AUC (pos class): {roc_auc}")
    logger.info(f"PR AUC (pos class): {pr_auc}")

    # class distribution and sizes
    import numpy as _np

    labels, counts = _np.unique(y_test, return_counts=True)
    class_dist = dict(zip([int(l) for l in labels], [int(c) for c in counts]))

    # stratified k-fold cross-validation
    cv_results = []
    k = 5
    for fold, (train_idx, test_idx) in enumerate(stratified_k_fold_indices(y, k=k, random_state=args.random_state), start=1):
        Xtr, Xte = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        cv_model = RandomForest(n_trees=args.n_trees, max_depth=args.max_depth, random_state=args.random_state)
        cv_model.fit(Xtr, ytr)
        yte_pred = cv_model.predict(Xte)
        yte_proba = None
        try:
            p = cv_model.predict_proba(Xte)
            yte_proba = p[:, 1] if p.shape[1] > 1 else p[:, 0]
        except Exception:
            yte_proba = None
        fold_acc = accuracy(yte, yte_pred)
        fold_per = per_class_metrics(yte, yte_pred)
        fold_roc = roc_auc_score(yte, yte_proba) if yte_proba is not None else None
        fold_pr = average_precision_score(yte, yte_proba) if yte_proba is not None else None
        cv_results.append({"fold": fold, "accuracy": fold_acc, "per_class": fold_per, "roc_auc": fold_roc, "pr_auc": fold_pr})

    # save a small report
    os.makedirs("results", exist_ok=True)
    report = {
        "accuracy": float(acc),
        "baseline_accuracy": float(baseline),
        "per_class": per_class,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "class_distribution": class_dist,
        "cv_results": cv_results,
    }
    with open(os.path.join("results", "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved evaluation report to results/report.json")

    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "rf_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "features": feature_names}, f)
    logger.info(f"Saved model to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--n-trees", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)

    args = parser.parse_args()
    main(args)
