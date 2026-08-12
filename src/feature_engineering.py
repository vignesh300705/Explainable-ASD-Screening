"""
feature_engineering.py

Stage 2. Derived behavioral features, each with an explicit mathematical
definition, plus a leakage check that flags any engineered feature whose
correlation with the target is suspiciously high (a proxy for "this
feature is functionally equivalent to the label").

Every function here operates on already-fitted-safe data: call
engineer_features() separately on X_train and X_test (never fit anything
inside it that depends on the full dataset). It only performs row-wise
arithmetic on existing columns, so there is no fit/transform state to leak
across the split.

Feature selection (correlation / mutual information / RFE / RF-importance /
SelectKBest / SHAP-based) is intentionally NOT implemented as a standalone
function here — per the project's research-integrity notes, any method
that "learns" which features to keep must be fit inside the training folds
of the CV pipeline (Stage 3+), not run once globally. select_features()
is left as a documented extension point for the modeling stage.
"""

import numpy as np
import pandas as pd

# AQ-10 item columns detected by naming convention (A1_Score..A10_Score).
def _a_score_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.lower().startswith("a") and "score" in c.lower()]


# Engineered features that are mathematically equivalent to `result`
# (sum or a scaling of sum(A1_Score..A10_Score)). These MUST be excluded
# whenever `result` itself is excluded (the "without_result" experiment) —
# otherwise the leakage just re-enters through the back door under a new
# column name. See LEAKAGE_DERIVED_COLS in preprocessing.py.
DERIVED_LEAKAGE_FEATURES = ["behavioral_total", "positive_response_ratio"]


def engineer_features(df: pd.DataFrame, age_col: str = "age", include_result_derived: bool = True) -> pd.DataFrame:
    """
    Add derived behavioral and demographic features.

    Definitions
    -----------
    behavioral_total          = sum(A1_Score..A10_Score)
                                 NOTE: this is mathematically identical to
                                 the raw `result` column (same leakage risk).
    positive_response_ratio   = behavioral_total / 10
    age_group                 = pandas.cut(age, bins=[0,18,30,45,60,120],
                                 labels=["<18","18-29","30-44","45-59","60+"])
    n_missing_items           = count of items among A1-A10 that were NaN
                                 before imputation (missingness itself can
                                 be informative and is NOT leakage, since it
                                 does not encode the answer values).

    Parameters
    ----------
    df : pandas.DataFrame
        Feature matrix (target already removed). Must contain
        A1_Score..A10_Score and, optionally, an age column.
    age_col : str, default "age"
        Name of the age column, if present.
    include_result_derived : bool, default True
        Set to False for the "without_result" ablation experiment. When
        False, `behavioral_total` and `positive_response_ratio` are NOT
        created, since they are leakage-equivalent to `result`.
        preprocess_experiment()'s exp_config["experiment_name"] tells you
        which value to pass: False when experiment_name == "without_result".

    Returns
    -------
    pandas.DataFrame
        Copy of df with derived columns appended.
    """
    df = df.copy()
    a_cols = _a_score_cols(df)

    if a_cols:
        numeric_items = df[a_cols].apply(pd.to_numeric, errors="coerce")
        df["n_missing_items"] = numeric_items.isna().sum(axis=1)
        if include_result_derived:
            df["behavioral_total"] = numeric_items.sum(axis=1, skipna=True)
            df["positive_response_ratio"] = df["behavioral_total"] / len(a_cols)

    if age_col in df.columns:
        age_numeric = pd.to_numeric(df[age_col], errors="coerce")
        df["age_group"] = pd.cut(
            age_numeric,
            bins=[0, 18, 30, 45, 60, 120],
            labels=["<18", "18-29", "30-44", "45-59", "60+"],
        )

    return df


def leakage_check(df_with_target: pd.DataFrame, target_col: str, candidate_cols: list = None,
                   corr_threshold: float = 0.95) -> pd.DataFrame:
    """
    Flag engineered (or raw) features whose absolute correlation with the
    numerically-encoded target exceeds corr_threshold — a practical proxy
    for "this feature is functionally equivalent to the label" as
    documented in the CLEAR-RD leakage audit.

    Parameters
    ----------
    df_with_target : pandas.DataFrame
        DataFrame containing both features and the target column. Should
        be computed on the TRAINING split only, to avoid using test-set
        information to make feature-inclusion decisions.
    target_col : str
        Name of the target column.
    candidate_cols : list of str, optional
        Columns to check. Defaults to all numeric columns except the target.
    corr_threshold : float, default 0.95
        Flag threshold. `result`/`behavioral_total` should both trip this.

    Returns
    -------
    pandas.DataFrame
        Columns ["feature", "abs_corr_with_target", "flagged"], sorted by
        abs_corr_with_target descending.
    """
    y_numeric = df_with_target[target_col].astype("category").cat.codes

    if candidate_cols is None:
        candidate_cols = df_with_target.select_dtypes(include=[np.number]).columns.tolist()
        candidate_cols = [c for c in candidate_cols if c != target_col]

    rows = []
    for col in candidate_cols:
        if col not in df_with_target.columns:
            continue
        col_numeric = pd.to_numeric(df_with_target[col], errors="coerce")
        corr = col_numeric.corr(y_numeric)
        abs_corr = float(abs(corr)) if pd.notna(corr) else np.nan
        rows.append({
            "feature": col,
            "abs_corr_with_target": abs_corr,
            "flagged": bool(abs_corr is not np.nan and abs_corr >= corr_threshold),
        })

    report = pd.DataFrame(rows).sort_values("abs_corr_with_target", ascending=False).reset_index(drop=True)
    return report


def select_features(*args, **kwargs):
    """
    STATUS: Extension point, not a standalone stage.

    Feature selection (correlation-based, mutual information, RFE,
    RF-importance, SelectKBest, SHAP-based) must be fit inside the
    training folds of the CV/hyperparameter-search pipeline in
    models.py (Stage 3+), not computed once on the full/training set here.
    Implement selection as a step inside the sklearn Pipeline passed to
    cross_val_score / Optuna in Stage 3-5.
    """
    raise NotImplementedError(
        "select_features() is intentionally not implemented here. "
        "Add feature selection as a Pipeline step inside the CV loop in models.py "
        "(Stage 3+) so it is fit on training folds only."
    )
