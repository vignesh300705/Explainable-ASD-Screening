"""
validation.py

Structural validation for the raw ASD screening dataset before any
preprocessing occurs. Catches common real-world problems: wrong/renamed
target column, missing AQ-10 item columns, non-binary target, empty data.
"""

import pandas as pd


def validate_data(df: pd.DataFrame, config: dict) -> dict:
    """
    Run structural sanity checks on the raw dataframe and auto-detect the
    target column name (UCI vs Kaggle exports use different casings).

    Parameters
    ----------
    df : pandas.DataFrame
        Raw dataset as returned by data_loader.load_data().
    config : dict
        Project configuration dictionary. Mutated in place if the target
        column name needs correcting.

    Returns
    -------
    dict
        Validation report with keys:
          - "passed" (bool)
          - "messages" (list[str])
    """
    report = {"passed": True, "messages": []}

    if df is None or df.empty:
        report["passed"] = False
        report["messages"].append("ERROR: Dataset is empty or failed to load.")
        return report

    candidate_names = ["Class/ASD", "Class_ASD", "class", "Class", "ASD", "ASD_traits", "Class/ASD Traits"]
    found_target = None
    for cand in candidate_names:
        if cand in df.columns:
            found_target = cand
            break

    if found_target is None:
        report["passed"] = False
        report["messages"].append(
            f"ERROR: Could not find target column among {candidate_names}. "
            f"Available columns: {list(df.columns)}"
        )
        return report

    if found_target != config["target_col"]:
        report["messages"].append(f"NOTE: Target column auto-corrected to '{found_target}'.")
        config["target_col"] = found_target

    a_score_cols = [c for c in df.columns if c.lower().startswith("a") and "score" in c.lower()]
    if len(a_score_cols) < 10:
        report["messages"].append(
            f"WARNING: Expected 10 AQ-10 item columns (A1_Score..A10_Score); found {len(a_score_cols)}. "
            f"Detected: {a_score_cols}"
        )

    if df[config["target_col"]].nunique() != 2:
        report["passed"] = False
        report["messages"].append("ERROR: Target column is not binary as expected for screening classification.")

    report["messages"].append(f"Target column: '{config['target_col']}'")
    report["messages"].append(f"Detected AQ-10 columns: {a_score_cols}")
    report["messages"].append(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    return report


def missing_value_report(df: pd.DataFrame):
    """
    Compute missing-value counts/percentages per column, treating common
    placeholder values (e.g., "?") as missing in addition to real NaNs.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw dataset.

    Returns
    -------
    tuple(pandas.DataFrame, pandas.DataFrame)
        (report_of_columns_with_missing_values, dataframe_with_placeholders_as_NaN)
    """
    placeholders = ["?", "unknown", "Unknown", "NaN", "nan", "", " "]
    df_check = df.replace(placeholders, pd.NA)
    missing = df_check.isna().sum()
    pct = (missing / len(df_check) * 100).round(2)
    report = pd.DataFrame({"missing_count": missing, "missing_pct": pct})
    report = report[report["missing_count"] > 0].sort_values("missing_pct", ascending=False)
    return report, df_check


def duplicate_report(df: pd.DataFrame) -> int:
    """
    Count fully duplicated rows in the dataset.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset to check.

    Returns
    -------
    int
        Number of fully duplicated rows.
    """
    return int(df.duplicated().sum())
