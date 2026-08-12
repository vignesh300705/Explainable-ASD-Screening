"""
models.py

STATUS: Stage 3 (baseline models) implemented here, with SMOTE-based
class-imbalance handling. Stages 4-5 (hyperparameter optimization, hybrid
ensemble) — added later, do not implement yet.

Stage 3 provides three functions, all leakage-safe and ALL meant to be
called once per ablation experiment (Experiment A "with_result",
Experiment B "without_result", Experiment C "demographics_only" from
preprocessing.py):

    cross_validate_baselines() — StratifiedKFold CV comparison across
        9 baseline classifiers. SMOTE is applied INSIDE each fold via an
        imblearn Pipeline, so oversampling only ever sees that fold's
        training portion — never the validation fold, never the test set.
        This is what tells you, per experiment arm, which models are
        strong and how much variance they have, without the imbalance
        distorting F1/recall the way it did on Experiment C's raw run.

    fit_baseline_models() — fits each baseline (with the same in-pipeline
        SMOTE step) on the FULL training split (no CV) so you have trained
        model objects ready for Stage 5 (stacking base learners) and
        Stage 6 (test-set evaluation). Never call .fit() on X_test/y_test
        here or anywhere, and SMOTE is never applied to X_test/y_test.

    get_baseline_models() — the 9 raw (unwrapped) estimators, exposed
        separately in case you need them without SMOTE for comparison.

Everything in this module operates on already-preprocessed arrays
(the output of preprocessing.build_preprocessing_pipeline(...).fit_transform()),
not raw dataframes.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


def get_baseline_models(random_seed: int) -> dict:
    """
    Instantiate the 9 baseline classifiers with the project's fixed seed
    wherever the estimator accepts one. XGBoost/LightGBM are included only
    if installed (both are in requirements.txt); a clear message prints if
    either import fails instead of a silent skip.

    Parameters
    ----------
    random_seed : int
        CONFIG["random_seed"].

    Returns
    -------
    dict
        {model_name: unfitted sklearn-compatible estimator}
    """
    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=random_seed),
        "DecisionTree": DecisionTreeClassifier(random_state=random_seed),
        "RandomForest": RandomForestClassifier(random_state=random_seed, n_jobs=-1),
        "SVM": SVC(probability=True, random_state=random_seed),
        "KNN": KNeighborsClassifier(),
        "GradientBoosting": GradientBoostingClassifier(random_state=random_seed),
        "AdaBoost": AdaBoostClassifier(random_state=random_seed),
    }

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            random_state=random_seed, eval_metric="logloss", n_jobs=-1
        )
    except ImportError:
        print("WARNING: xgboost not installed — skipping XGBoost. Run: pip install xgboost")

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(random_state=random_seed, n_jobs=-1, verbose=-1)
    except ImportError:
        print("WARNING: lightgbm not installed — skipping LightGBM. Run: pip install lightgbm")

    return models


def _smote_k_neighbors(y_train, default_k: int = 5) -> int:
    """
    SMOTE's k_neighbors must be strictly less than the minority class
    count, or it raises. With StratifiedKFold splitting an already-small
    dataset further, a fold's minority class can shrink below 6. This
    clamps k_neighbors down automatically instead of letting CV crash
    partway through.

    Parameters
    ----------
    y_train : array-like
        Labels for the data SMOTE will be applied to (one fold's training
        portion, or the full training split).
    default_k : int, default 5
        SMOTE's normal default.

    Returns
    -------
    int
        min(default_k, minority_class_count - 1), floored at 1.
    """
    counts = pd.Series(y_train).value_counts()
    minority_count = int(counts.min())
    return max(1, min(default_k, minority_count - 1))


def _wrap_with_smote(name: str, estimator, y_train, random_seed: int) -> ImbPipeline:
    """
    Wrap a single estimator in an imblearn Pipeline with SMOTE as the
    first step, so SMOTE.fit_resample() only ever runs on the training
    data actually passed to .fit() — inside a CV fold when used with
    cross_validate(), or once on the full training split when used with
    fit_baseline_models(). It is never applied to a validation/test fold.

    Parameters
    ----------
    name : str
        Model name, only used in the "clf" step label.
    estimator : sklearn-compatible estimator
        Unfitted classifier.
    y_train : array-like
        Used only to compute a safe k_neighbors for SMOTE (see
        _smote_k_neighbors).
    random_seed : int
        CONFIG["random_seed"].

    Returns
    -------
    imblearn.pipeline.Pipeline
        Pipeline([("smote", SMOTE(...)), ("clf", estimator)])
    """
    k = _smote_k_neighbors(y_train)
    smote = SMOTE(random_state=random_seed, k_neighbors=k)
    return ImbPipeline(steps=[("smote", smote), ("clf", estimator)])


def cross_validate_baselines(X_train, y_train, config: dict, models: dict = None,
                              use_smote: bool = True) -> pd.DataFrame:
    """
    StratifiedKFold cross-validation for every baseline model, scored on
    accuracy, F1, and ROC-AUC simultaneously.

    Parameters
    ----------
    X_train : array-like
        Preprocessed (imputed/scaled/encoded) training features for ONE
        experiment arm — output of the fitted ColumnTransformer's
        .fit_transform() in preprocessing.py.
    y_train : array-like
        Training labels for the same arm.
    config : dict
        Must contain "cv_folds", "random_seed", and "experiment_name"
        (the latter is only used to label the output, not for logic).
    models : dict, optional
        Output of get_baseline_models(). If None, built fresh from
        config["random_seed"].
    use_smote : bool, default True
        If True, each model is wrapped in an imblearn Pipeline with SMOTE
        as the first step, refit inside every CV fold (leakage-safe — the
        held-out fold is never oversampled). Set False to reproduce the
        original (imbalance-unadjusted) numbers for comparison.

    Returns
    -------
    pandas.DataFrame
        Long-format results with columns:
        ["experiment", "model", "metric", "mean", "std"]
        One row per (model, metric) pair.
    """
    if models is None:
        models = get_baseline_models(config["random_seed"])

    cv = StratifiedKFold(
        n_splits=config["cv_folds"], shuffle=True, random_state=config["random_seed"]
    )
    scoring = ["accuracy", "f1", "roc_auc"]
    experiment_name = config.get("experiment_name", "unspecified")

    rows = []
    for name, estimator in models.items():
        if use_smote:
            run_estimator = _wrap_with_smote(name, estimator, y_train, config["random_seed"])
        else:
            run_estimator = estimator
        scores = cross_validate(run_estimator, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        for metric in scoring:
            key = f"test_{metric}"
            rows.append({
                "experiment": experiment_name,
                "model": name,
                "metric": metric,
                "mean": float(np.mean(scores[key])),
                "std": float(np.std(scores[key])),
            })
        print(f"[{experiment_name}] {name}: "
              f"acc={np.mean(scores['test_accuracy']):.4f} "
              f"f1={np.mean(scores['test_f1']):.4f} "
              f"roc_auc={np.mean(scores['test_roc_auc']):.4f}")

    return pd.DataFrame(rows)


def fit_baseline_models(X_train, y_train, config: dict, models: dict = None,
                         use_smote: bool = True) -> dict:
    """
    Fit every baseline model on the FULL training split (no CV held-out
    fold). These fitted objects feed Stage 5 (stacking base learners) and
    Stage 6 (final test-set evaluation) — never re-fit them on test data,
    and SMOTE (if enabled) is never applied to X_test/y_test.

    Parameters
    ----------
    X_train : array-like
        Preprocessed training features for ONE experiment arm.
    y_train : array-like
        Training labels for the same arm.
    config : dict
        Must contain "random_seed".
    models : dict, optional
        Output of get_baseline_models(). If None, built fresh.
    use_smote : bool, default True
        If True, each model is wrapped in an imblearn Pipeline with SMOTE
        as the first step before fitting on the full training split.

    Returns
    -------
    dict
        {model_name: fitted estimator or fitted imblearn Pipeline}
    """
    if models is None:
        models = get_baseline_models(config["random_seed"])

    fitted = {}
    for name, estimator in models.items():
        if use_smote:
            run_estimator = _wrap_with_smote(name, estimator, y_train, config["random_seed"])
        else:
            run_estimator = estimator
        run_estimator.fit(X_train, y_train)
        fitted[name] = run_estimator
    return fitted


# ---------------------------------------------------------------------------
# Stage 4 — Hyperparameter optimization (Optuna, CV-scored only; test set
# stays untouched throughout this entire module, per research-integrity
# notes in README.md).
# ---------------------------------------------------------------------------

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Search spaces for the models worth tuning (tree/boosting models and the
# two margin-based models benefit most from tuning; LR/DecisionTree/KNN/
# AdaBoost are left at defaults since they gain comparatively little and
# every extra tuned model multiplies Stage 4's runtime across 3 experiment
# arms x N models).
TUNABLE_MODELS = ["RandomForest", "SVM", "GradientBoosting", "XGBoost", "LightGBM"]


def _suggest_params(trial: "optuna.Trial", model_name: str) -> dict:
    """Return a hyperparameter dict sampled from this trial for the given
    model name. Ranges are intentionally modest given the dataset is only
    ~560 training rows — wide ranges just waste trials overfitting CV."""
    if model_name == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        }
    if model_name == "SVM":
        return {
            "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 1e0, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear"]),
        }
    if model_name == "GradientBoosting":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        }
    raise ValueError(f"No search space defined for '{model_name}'.")


def _build_tuned_estimator(model_name: str, params: dict, random_seed: int):
    """Instantiate model_name with sampled params + the fixed seed."""
    if model_name == "RandomForest":
        return RandomForestClassifier(random_state=random_seed, n_jobs=-1, **params)
    if model_name == "SVM":
        return SVC(probability=True, random_state=random_seed, **params)
    if model_name == "GradientBoosting":
        return GradientBoostingClassifier(random_state=random_seed, **params)
    if model_name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=random_seed, eval_metric="logloss", n_jobs=-1, **params)
    if model_name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=random_seed, n_jobs=-1, verbose=-1, **params)
    raise ValueError(f"No builder defined for '{model_name}'.")


def optimize_model(model_name: str, X_train, y_train, config: dict,
                    n_trials: int = 30, use_smote: bool = True) -> dict:
    """
    Optuna hyperparameter search for ONE model, scored via StratifiedKFold
    CV on the training split only (config["cv_folds"] folds, ROC-AUC
    objective). The test set is never touched here.

    Parameters
    ----------
    model_name : str
        One of TUNABLE_MODELS.
    X_train : array-like
        Preprocessed training features for ONE experiment arm.
    y_train : array-like
        Training labels for the same arm.
    config : dict
        Must contain "cv_folds", "random_seed".
    n_trials : int, default 30
        Optuna trial budget. 30 is a reasonable start given the small
        dataset; raise if you have compute time to spare.
    use_smote : bool, default True
        Same in-fold SMOTE behavior as cross_validate_baselines().

    Returns
    -------
    dict
        {"model_name", "best_params", "best_cv_roc_auc", "best_estimator"}
        best_estimator is UNFITTED (built with best_params) — fit it
        yourself with fit_baseline_models-style code, or feed straight
        into build_hybrid_model().
    """
    if model_name not in TUNABLE_MODELS:
        raise ValueError(f"'{model_name}' is not tunable. Choose from {TUNABLE_MODELS}.")

    cv = StratifiedKFold(
        n_splits=config["cv_folds"], shuffle=True, random_state=config["random_seed"]
    )

    def objective(trial):
        params = _suggest_params(trial, model_name)
        estimator = _build_tuned_estimator(model_name, params, config["random_seed"])
        if use_smote:
            estimator = _wrap_with_smote(model_name, estimator, y_train, config["random_seed"])
        scores = cross_validate(estimator, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        return float(np.mean(scores["test_score"]))

    sampler = optuna.samplers.TPESampler(seed=config["random_seed"])
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_estimator = _build_tuned_estimator(model_name, study.best_params, config["random_seed"])
    print(f"[{config.get('experiment_name','?')}] {model_name} tuned: "
          f"best_cv_roc_auc={study.best_value:.4f} params={study.best_params}")

    return {
        "model_name": model_name,
        "best_params": study.best_params,
        "best_cv_roc_auc": float(study.best_value),
        "best_estimator": best_estimator,
    }


def optimize_all(X_train, y_train, config: dict, n_trials: int = 30,
                  model_names: list = None, use_smote: bool = True) -> dict:
    """
    Run optimize_model() for every model in TUNABLE_MODELS (or a subset).

    Parameters
    ----------
    X_train, y_train : array-like
        Training data for ONE experiment arm.
    config : dict
        Must contain "cv_folds", "random_seed", "experiment_name".
    n_trials : int, default 30
        Passed through to optimize_model() for each model.
    model_names : list of str, optional
        Defaults to TUNABLE_MODELS.
    use_smote : bool, default True

    Returns
    -------
    dict
        {model_name: optimize_model() result dict}
    """
    model_names = model_names or TUNABLE_MODELS
    return {name: optimize_model(name, X_train, y_train, config, n_trials, use_smote)
            for name in model_names}


# ---------------------------------------------------------------------------
# Stage 5 — Hybrid stacking ensemble (LR, RF, XGBoost, SVM base learners,
# OOF predictions feeding a Logistic Regression meta-learner).
# ---------------------------------------------------------------------------

from sklearn.ensemble import StackingClassifier


def build_hybrid_model(config: dict, tuned_estimators: dict = None,
                        use_smote: bool = True) -> ImbPipeline:
    """
    Build (but do not fit) the stacking ensemble: LR, RF, XGBoost, SVM base
    learners feeding out-of-fold predictions into a Logistic Regression
    meta-learner. StackingClassifier handles the OOF mechanic internally
    via its own internal cross_val_predict on whatever data you .fit() it
    with — so calling .fit(X_train, y_train) here is still test-set-safe
    as long as X_train/y_train are themselves already train-only.

    Parameters
    ----------
    config : dict
        Must contain "cv_folds", "random_seed".
    tuned_estimators : dict, optional
        Output of optimize_all() (or a subset of it) — if a model name
        matches one of the 4 base learners ("RandomForest", "SVM"), its
        tuned best_estimator is used instead of the default. XGBoost is
        always used as a base learner name-matched the same way.
    use_smote : bool, default True
        Wraps the whole stacking classifier in an outer SMOTE step, so
        oversampling happens once before the internal OOF base-learner
        fitting — matches how fit_baseline_models() handles SMOTE for a
        single classifier.

    Returns
    -------
    imblearn.pipeline.Pipeline or sklearn.ensemble.StackingClassifier
        Unfitted. Call .fit(X_train, y_train) on it directly.
    """
    seed = config["random_seed"]
    tuned_estimators = tuned_estimators or {}

    def _pick(name, default):
        if name in tuned_estimators:
            return tuned_estimators[name]["best_estimator"]
        return default

    from xgboost import XGBClassifier

    base_learners = [
        ("lr", LogisticRegression(max_iter=2000, random_state=seed)),
        ("rf", _pick("RandomForest", RandomForestClassifier(random_state=seed, n_jobs=-1))),
        ("xgb", _pick("XGBoost", XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=-1))),
        ("svm", _pick("SVM", SVC(probability=True, random_state=seed))),
    ]
    meta_learner = LogisticRegression(max_iter=2000, random_state=seed)

    cv = StratifiedKFold(n_splits=config["cv_folds"], shuffle=True, random_state=seed)
    stack = StackingClassifier(
        estimators=base_learners,
        final_estimator=meta_learner,
        cv=cv,
        n_jobs=-1,
        passthrough=False,
    )

    if use_smote:
        # y_train isn't available at build time, so k_neighbors defaults
        # to 5 here; if you hit a SMOTE k_neighbors error when fitting,
        # rebuild with a smaller value manually for very small folds.
        smote = SMOTE(random_state=seed)
        return ImbPipeline(steps=[("smote", smote), ("clf", stack)])
    return stack