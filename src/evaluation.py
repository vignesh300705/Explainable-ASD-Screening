"""
evaluation.py

Stage 6: Comprehensive Metric Evaluation & Statistical Significance Testing.

Provides:
  - compute_classification_metrics(): Accuracy, Precision, Recall/Sensitivity,
    Specificity, F1, ROC-AUC, PR-AUC, MCC, Balanced Accuracy, PPV, NPV.
  - evaluate_model(): Single model test evaluation.
  - run_mcnemar_test(): McNemar's test for paired model accuracy comparison.
  - run_wilcoxon_test(): Wilcoxon signed-rank test for paired CV fold metrics.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
    matthews_corrcoef,
    balanced_accuracy_score,
    confusion_matrix,
)


def compute_classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    """
    Compute comprehensive metric suite for binary classification.

    Parameters
    ----------
    y_true : array-like
        True ground-truth labels (0/1).
    y_pred : array-like
        Predicted binary labels (0/1).
    y_proba : array-like, optional
        Predicted positive-class probabilities.

    Returns
    -------
    dict
        Dictionary containing all 11 evaluation metrics.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)  # Sensitivity
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    ppv = precision  # Positive Predictive Value
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    roc_auc = np.nan
    pr_auc = np.nan

    if y_proba is not None:
        try:
            roc_auc = roc_auc_score(y_true, y_proba)
            p_prec, p_rec, _ = precision_recall_curve(y_true, y_proba)
            pr_auc = auc(p_rec, p_prec)
        except Exception:
            pass

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall_sensitivity": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "roc_auc": float(roc_auc) if not np.isnan(roc_auc) else None,
        "pr_auc": float(pr_auc) if not np.isnan(pr_auc) else None,
        "mcc": float(mcc),
        "balanced_accuracy": float(balanced_acc),
        "ppv": float(ppv),
        "npv": float(npv),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_model(model, X_test, y_test, model_name: str, experiment_name: str) -> dict:
    """
    Evaluate a fitted estimator on the test set.

    Parameters
    ----------
    model : fitted sklearn estimator
    X_test : array-like
    y_test : array-like
    model_name : str
    experiment_name : str

    Returns
    -------
    dict
        Evaluation results with metadata.
    """
    y_pred = model.predict(X_test)
    y_proba = None

    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except Exception:
            pass
    elif hasattr(model, "decision_function"):
        try:
            y_proba = model.decision_function(X_test)
        except Exception:
            pass

    metrics = compute_classification_metrics(y_test, y_pred, y_proba)
    metrics["model"] = model_name
    metrics["experiment"] = experiment_name
    return metrics


def run_mcnemar_test(y_true, y_pred_model1, y_pred_model2) -> dict:
    """
    McNemar's test for paired binary classification predictions.

    Tests if model2 significantly reduces prediction errors compared to model1.

    Returns
    -------
    dict
        {"b": count_model1_correct_model2_wrong, "c": count_model1_wrong_model2_correct,
         "statistic": float, "p_value": float, "significant_005": bool}
    """
    y_true = np.array(y_true)
    y1 = np.array(y_pred_model1)
    y2 = np.array(y_pred_model2)

    correct1 = (y1 == y_true)
    correct2 = (y2 == y_true)

    # b: model 1 correct, model 2 wrong
    b = int(np.sum(correct1 & ~correct2))
    # c: model 1 wrong, model 2 correct
    c = int(np.sum(~correct1 & correct2))

    if (b + c) == 0:
        stat, p_val = 0.0, 1.0
    else:
        # Continuity-corrected chi-squared statistic
        stat = float(((abs(b - c) - 1) ** 2) / (b + c))
        p_val = float(stats.chi2.sf(stat, df=1))

    return {
        "b_model1_right_model2_wrong": b,
        "c_model1_wrong_model2_right": c,
        "statistic": stat,
        "p_value": p_val,
        "significant_005": p_val < 0.05,
    }


def run_wilcoxon_test(scores_model1: list, scores_model2: list) -> dict:
    """
    Paired Wilcoxon signed-rank test across CV fold scores.

    Returns
    -------
    dict
        {"statistic": float, "p_value": float, "significant_005": bool}
    """
    scores1 = np.array(scores_model1)
    scores2 = np.array(scores_model2)

    diff = scores2 - scores1
    if np.all(diff == 0):
        return {"statistic": 0.0, "p_value": 1.0, "significant_005": False}

    res = stats.wilcoxon(scores1, scores2)
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "significant_005": bool(res.pvalue < 0.05),
    }
