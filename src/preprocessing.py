"""
preprocessing.py

Stage 2. Leakage-safe preprocessing, built explicitly around the project's
central research design decision: every downstream experiment is run in
THREE variants —

    Experiment A ("with_result")       — includes `result` (the AQ-10 total
                                          score), matching how most published
                                          AQ-10/Q-CHAT-10 papers set up the task.
    Experiment B ("without_result")    — drops `result` only. The raw
                                          A1_Score..A10_Score items remain,
                                          so this does NOT actually remove
                                          the leakage (a model can just
                                          re-derive the sum internally) —
                                          included specifically to demonstrate
                                          that the "obvious" fix isn't enough.
    Experiment C ("demographics_only") — drops `result` AND every AQ-10 item
                                          column. This is the genuinely
                                          leakage-free arm, comparable to
                                          CLEAR-RD's leakage-free benchmark.

This module never fits anything (imputer, scaler, encoder) on the full
dataset. All fitting happens inside train_test_split_stratified() /
build_preprocessing_pipeline() on training folds only, per the project's
research-integrity notes.
"""

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns that are a deterministic function of A1_Score..A10_Score and must
# be dropped together in the leakage-free ("without_result") experiment.
# `result` is the literal sum; if the target itself is threshold-derived
# from `result`, leaving these in is exactly the leakage pattern the
# CLEAR-RD audit flagged.
LEAKAGE_DERIVED_COLS = ["result"]

# Regex used to find the AQ-10 item columns themselves (A1_Score..A10_Score)
# at drop-time, since exact column names/casing vary between UCI/Kaggle
# exports. IMPORTANT: dropping `result` alone is NOT sufficient for a
# genuinely leakage-free experiment, because the target is a deterministic
# threshold function of these raw items (sum(A1..A10) >= cutoff). A model
# can reconstruct that sum internally even without the pre-computed
# `result` column. The "demographics_only" experiment below drops these
# items too, matching CLEAR-RD's leakage-free benchmark configuration.
AQ10_ITEM_PATTERN = re.compile(r"^a\d+_?score$", re.IGNORECASE)

# Columns that are identifiers/near-constant/not predictive and are dropped
# in both experiment variants regardless of the ablation setting.
ALWAYS_DROP_COLS = ["age_desc"]


def _aq10_item_cols(df: pd.DataFrame) -> list:
    """Find AQ-10 item columns (A1_Score..A10_Score) by pattern, robust to
    export naming differences (UCI vs Kaggle)."""
    return [c for c in df.columns if AQ10_ITEM_PATTERN.match(c.replace(" ", ""))]


def get_experiment_configs(base_config: dict) -> dict:
    """
    Build the three ablation experiment configs from the base project config.

    Parameters
    ----------
    base_config : dict
        The project CONFIG dictionary (see config.py).

    Returns
    -------
    dict
        {"with_result": {...}, "without_result": {...}, "demographics_only": {...}},
        each a shallow copy of base_config plus "experiment_name",
        "drop_cols", "drop_aq10_items", and "include_result_derived" keys.

        - "with_result":        nothing dropped (matches most published papers)
        - "without_result":     drops `result` only; AQ-10 items remain —
                                 demonstrates that this alone does NOT fix leakage
        - "demographics_only":  drops `result` AND all AQ-10 items — the
                                 genuinely leakage-free benchmark arm
    """
    experiments = {}
    specs = [
        ("with_result", [], False),
        ("without_result", LEAKAGE_DERIVED_COLS, False),
        ("demographics_only", LEAKAGE_DERIVED_COLS, True),
    ]
    for name, extra_drops, drop_items in specs:
        cfg = dict(base_config)
        cfg["experiment_name"] = name
        cfg["drop_cols"] = list(set(ALWAYS_DROP_COLS + extra_drops))
        cfg["drop_aq10_items"] = drop_items
        cfg["include_result_derived"] = (name == "with_result")
        experiments[name] = cfg
    return experiments


def train_test_split_stratified(df: pd.DataFrame, config: dict):
    """
    Stratified train/test split using the project's fixed seed and test_size.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned dataset (post missing-value normalization), still containing
        the target column.
    config : dict
        Must contain "target_col", "test_size", "random_seed".

    Returns
    -------
    tuple(pandas.DataFrame, pandas.DataFrame, pandas.Series, pandas.Series)
        X_train, X_test, y_train, y_test. The target column is removed from
        X_train/X_test.
    """
    target_col = config["target_col"]
    y = df[target_col]
    X = df.drop(columns=[target_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["test_size"],
        random_state=config["random_seed"],
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessing_pipeline(X_train: pd.DataFrame, config: dict) -> ColumnTransformer:
    """
    Build a ColumnTransformer for numeric + categorical preprocessing.
    Must be `.fit()` on X_train only — never on X_test or the full dataset.

    Parameters
    ----------
    X_train : pandas.DataFrame
        Training features, with `config["drop_cols"]` already dropped by
        the caller (see apply_experiment_drop()).
    config : dict
        Experiment config from get_experiment_configs().

    Returns
    -------
    sklearn.compose.ColumnTransformer
        Unfitted transformer. Fit it on X_train, then transform X_train
        and X_test with the same fitted instance.
    """
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])
    return preprocessor


def apply_experiment_drop(X: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Drop the columns specified by the experiment config: named leakage-derived
    columns for "without_result"/"demographics_only", always-drop columns for
    all variants, and (for "demographics_only") every AQ-10 item column
    found dynamically by pattern.

    Parameters
    ----------
    X : pandas.DataFrame
        Feature matrix (target already removed).
    config : dict
        Experiment config with "drop_cols" and "drop_aq10_items" keys.

    Returns
    -------
    pandas.DataFrame
        X with the relevant columns dropped (missing columns ignored).
    """
    cols_to_drop = [c for c in config["drop_cols"] if c in X.columns]
    if config.get("drop_aq10_items", False):
        cols_to_drop += _aq10_item_cols(X)
    cols_to_drop = list(dict.fromkeys(cols_to_drop))  # dedupe, keep order
    return X.drop(columns=cols_to_drop)


def preprocess_experiment(df: pd.DataFrame, base_config: dict, experiment_name: str):
    """
    End-to-end leakage-safe preprocessing for a single ablation experiment.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned raw dataset (post missing-value normalization), still
        containing the target column and all raw feature columns.
    base_config : dict
        Project CONFIG dictionary.
    experiment_name : str
        One of "with_result" or "without_result".

    Returns
    -------
    dict
        {
          "X_train_raw", "X_test_raw",   # post-drop, pre-transform (for feature_engineering.py)
          "y_train", "y_test",
          "preprocessor",                # unfitted ColumnTransformer
          "config",                      # this experiment's config
        }
    """
    experiments = get_experiment_configs(base_config)
    if experiment_name not in experiments:
        raise ValueError(f"Unknown experiment_name '{experiment_name}'. Expected one of {list(experiments)}.")
    exp_config = experiments[experiment_name]

    X_train, X_test, y_train, y_test = train_test_split_stratified(df, exp_config)
    X_train = apply_experiment_drop(X_train, exp_config)
    X_test = apply_experiment_drop(X_test, exp_config)

    preprocessor = build_preprocessing_pipeline(X_train, exp_config)

    return {
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "config": exp_config,
    }