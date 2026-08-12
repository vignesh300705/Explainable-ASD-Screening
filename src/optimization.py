"""
src/optimization.py
Stage 4 — Hyperparameter Optimization (Optuna, CV-only, per experiment arm)

Design notes
------------
- Tuning is done ENTIRELY on the training fold data (X_train, y_train) via
  StratifiedKFold CV. The held-out test set is never touched here.
- One Optuna study is run per (model_name, arm) pair, where arm is
  "with_result" (Experiment A) or "without_result" (Experiment B).
- Primary metric defaults to ROC-AUC (imbalance-robust); pass
  scoring="f1" if you'd rather optimize for F1 given the weak F1 scores
  you saw for some models in Stage 3 (e.g. SVM f1=0.061).
- Every trial's params + score are kept (study.trials_dataframe()) so you
  can report search behavior in the paper's methodology section, not just
  the final best config.
"""

import json
import os
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

MODEL_NAMES = [
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVM",
    "KNN",
    "GradientBoosting",
    "AdaBoost",
    "XGBoost",
    "LightGBM",
]


# --------------------------------------------------------------------------
# Search spaces
# --------------------------------------------------------------------------
def get_search_space(trial, model_name, random_state=42):
    """Return an instantiated sklearn-compatible model for this trial."""

    if model_name == "LogisticRegression":
        params = {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
            "solver": "liblinear",  # supports both l1 and l2
            "max_iter": 2000,
            "random_state": random_state,
        }
        return LogisticRegression(**params), params

    if model_name == "DecisionTree":
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "random_state": random_state,
        }
        return DecisionTreeClassifier(**params), params

    if model_name == "RandomForest":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            "random_state": random_state,
            "n_jobs": -1,
        }
        return RandomForestClassifier(**params), params

    if model_name == "SVM":
        kernel = trial.suggest_categorical("kernel", ["rbf", "linear", "poly"])
        params = {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "kernel": kernel,
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
            "probability": True,  # needed for ROC-AUC / stacking OOF later
            "random_state": random_state,
        }
        if kernel == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 4)
        return SVC(**params), params

    if model_name == "KNN":
        params = {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 25),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_categorical("p", [1, 2]),  # manhattan / euclidean
        }
        return KNeighborsClassifier(**params), params

    if model_name == "GradientBoosting":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "random_state": random_state,
        }
        return GradientBoostingClassifier(**params), params

    if model_name == "AdaBoost":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=25),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 2.0, log=True),
            "random_state": random_state,
        }
        return AdaBoostClassifier(**params), params

    if model_name == "XGBoost":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed")
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "random_state": random_state,
            "eval_metric": "logloss",
            "n_jobs": -1,
        }
        return XGBClassifier(**params), params

    if model_name == "LightGBM":
        if LGBMClassifier is None:
            raise ImportError("lightgbm is not installed")
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 7, 127),
            "max_depth": trial.suggest_int("max_depth", -1, 12),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        return LGBMClassifier(**params), params

    raise ValueError(f"Unknown model_name: {model_name}")


# --------------------------------------------------------------------------
# Objective + single-model optimization
# --------------------------------------------------------------------------
def make_objective(model_name, X, y, cv, scoring, random_state):
    def objective(trial):
        model, _ = get_search_space(trial, model_name, random_state=random_state)
        try:
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        except Exception as e:
            # Prune degenerate trials (e.g. invalid param combos) instead of crashing the study
            raise optuna.TrialPruned(str(e))
        return scores.mean()

    return objective


def optimize_model(model_name, X, y, config, n_trials=50, scoring="roc_auc"):
    """Run one Optuna study for one model. Returns dict with best params/score + trials df."""
    cv = StratifiedKFold(
        n_splits=config.get("cv_folds", 5),
        shuffle=True,
        random_state=config.get("random_state", 42),
    )
    sampler = optuna.samplers.TPESampler(seed=config.get("random_state", 42))
    study = optuna.create_study(direction="maximize", sampler=sampler)

    objective = make_objective(
        model_name, X, y, cv, scoring, config.get("random_state", 42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return {
        "model_name": model_name,
        "best_score": study.best_value,
        "best_params": study.best_params,
        "trials_df": study.trials_dataframe(),
    }


# --------------------------------------------------------------------------
# Full sweep across all models, for one experiment arm
# --------------------------------------------------------------------------
def optimize_all_models(
    X, y, config, arm_label, model_names=None, n_trials=50, scoring="roc_auc"
):
    """
    arm_label: "with_result" (Experiment A) or "without_result" (Experiment B)
    Saves:
      stage4_optuna_summary_<arm_label>.csv   (best score/params per model)
      stage4_best_params_<arm_label>.json     (best params per model, for Stage 5)
      stage4_trials_<model>_<arm_label>.csv   (full trial history, one per model)
    Returns: summary DataFrame, best_params dict
    """
    model_names = model_names or MODEL_NAMES
    results_dir = config["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    summary_rows = []
    all_best_params = {}

    for model_name in model_names:
        if model_name == "XGBoost" and XGBClassifier is None:
            print(f"[{arm_label}] Skipping XGBoost (xgboost not installed)")
            continue
        if model_name == "LightGBM" and LGBMClassifier is None:
            print(f"[{arm_label}] Skipping LightGBM (lightgbm not installed)")
            continue

        result = optimize_model(
            model_name, X, y, config, n_trials=n_trials, scoring=scoring
        )
        print(
            f"[{arm_label}] {model_name}: best_{scoring}="
            f"{result['best_score']:.4f} | best_params={result['best_params']}"
        )

        summary_rows.append(
            {
                "arm": arm_label,
                "model": model_name,
                f"best_cv_{scoring}": result["best_score"],
                "best_params": json.dumps(result["best_params"]),
            }
        )
        all_best_params[model_name] = result["best_params"]

        result["trials_df"].to_csv(
            os.path.join(results_dir, f"stage4_trials_{model_name}_{arm_label}.csv"),
            index=False,
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        os.path.join(results_dir, f"stage4_optuna_summary_{arm_label}.csv"),
        index=False,
    )
    with open(
        os.path.join(results_dir, f"stage4_best_params_{arm_label}.json"), "w"
    ) as f:
        json.dump(all_best_params, f, indent=2)

    return summary_df, all_best_params