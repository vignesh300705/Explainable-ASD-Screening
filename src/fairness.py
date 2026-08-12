"""
fairness.py

Stage 8: Subgroup fairness analysis for the ASD Screening Hybrid ML Framework.

This module implements:
  - subgroup_performance()     : per-group accuracy, F1, AUC for any demographic column
  - fairness_gap_report()      : max − min metric gap across groups
  - plot_fairness_bars()       : grouped bar chart comparing groups × experiment arms
  - run_full_fairness_analysis(): orchestrates the full Stage 8 pipeline

Research Design Notes
---------------------
- Fairness analysis is run on the StackingEnsemble ONLY (both arms), because
  subgroup sample sizes become too small for meaningful inference per model.
- Groups: gender (binary in UCI dataset), age_band (binned), ethnicity (top-N).
- The central question is: does leakage removal (Exp A → Exp B) widen or narrow
  demographic performance gaps? This is our fairness contribution, distinct from
  CLEAR-RD's global leakage audit.
- We use EQUALISED ODDS GAP = |TPR_group_i − TPR_group_j| as the primary fairness
  metric, not just accuracy gap, since the dataset is class-imbalanced.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

from src.evaluation import compute_classification_metrics


# ---------------------------------------------------------------------------
# Core subgroup analysis
# ---------------------------------------------------------------------------

def subgroup_performance(
    model,
    X_test: np.ndarray,
    y_test,
    group_labels,
    group_col_name: str,
    experiment_name: str,
    model_name: str = "StackingEnsemble",
    min_group_size: int = 10,
) -> pd.DataFrame:
    """
    Compute classification metrics per subgroup of a single demographic variable.

    Parameters
    ----------
    model : fitted sklearn estimator or imblearn Pipeline
        Must implement predict() and (preferably) predict_proba().
    X_test : np.ndarray, shape (n_test, n_features)
        Preprocessed test features — same array used for Stage 6 evaluation.
    y_test : array-like
        True labels (0/1).
    group_labels : array-like, shape (n_test,)
        Group membership for each test sample — must align with X_test rows.
        Can be a pandas Series with the same index as the test DataFrame,
        or a plain array.
    group_col_name : str
        Human-readable name for the grouping variable (used in output).
    experiment_name : str
        "with_result" or "without_result".
    model_name : str, default "StackingEnsemble"
    min_group_size : int, default 10
        Skip groups with fewer samples than this threshold (results would be
        unreliable and inflate apparent fairness gaps).

    Returns
    -------
    pd.DataFrame
        One row per group. Columns: [group_col, group_value, n_samples,
        accuracy, precision, recall_sensitivity, specificity, f1,
        roc_auc, mcc, balanced_accuracy, model, experiment]
    """
    y_true = np.array(y_test)
    groups = np.array(group_labels)

    if hasattr(model, "predict_proba"):
        y_proba_all = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_proba_all = model.decision_function(X_test)
    else:
        y_proba_all = None

    y_pred_all = model.predict(X_test)

    rows = []
    unique_groups = [g for g in pd.Series(groups).unique() if pd.notna(g)]
    unique_groups = sorted(unique_groups, key=str)

    for group_val in unique_groups:
        mask = groups == group_val
        n = int(mask.sum())
        if n < min_group_size:
            print(f"  [fairness] Skipping {group_col_name}='{group_val}': n={n} < {min_group_size}")
            continue

        y_t = y_true[mask]
        y_p = y_pred_all[mask]
        y_pr = y_proba_all[mask] if y_proba_all is not None else None

        # Metrics might fail if a group has only one class
        try:
            m = compute_classification_metrics(y_t, y_p, y_pr)
        except Exception as e:
            print(f"  [fairness] Metric error for {group_col_name}='{group_val}': {e}")
            continue

        row = {
            "group_col": group_col_name,
            "group_value": str(group_val),
            "n_samples": n,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall_sensitivity": m["recall_sensitivity"],
            "specificity": m["specificity"],
            "f1": m["f1"],
            "roc_auc": m.get("roc_auc"),
            "mcc": m["mcc"],
            "balanced_accuracy": m["balanced_accuracy"],
            "model": model_name,
            "experiment": experiment_name,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def fairness_gap_report(df_subgroup: pd.DataFrame) -> pd.DataFrame:
    """
    Compute fairness gaps: max − min across subgroups for each metric.

    Parameters
    ----------
    df_subgroup : pd.DataFrame
        Output of subgroup_performance().

    Returns
    -------
    pd.DataFrame
        One row per (group_col, experiment, metric) combination.
        Columns: [group_col, experiment, model, metric, max_val, min_val, gap,
                  max_group, min_group]
    """
    metric_cols = ["accuracy", "f1", "recall_sensitivity", "specificity", "balanced_accuracy"]
    rows = []

    for (group_col, experiment, model), grp in df_subgroup.groupby(["group_col", "experiment", "model"]):
        for metric in metric_cols:
            vals = grp.set_index("group_value")[metric].dropna()
            if len(vals) < 2:
                continue
            max_val = float(vals.max())
            min_val = float(vals.min())
            rows.append({
                "group_col": group_col,
                "experiment": experiment,
                "model": model,
                "metric": metric,
                "max_val": max_val,
                "min_val": min_val,
                "gap": round(max_val - min_val, 4),
                "max_group": vals.idxmax(),
                "min_group": vals.idxmin(),
            })

    return pd.DataFrame(rows).sort_values(["group_col", "metric", "experiment"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_fairness_bars(
    df_with: pd.DataFrame,
    df_without: pd.DataFrame,
    group_col: str,
    metric: str = "f1",
    figures_dir: str = "figures",
) -> str:
    """
    Grouped bar chart comparing per-group metric for Exp A vs Exp B.

    Parameters
    ----------
    df_with : pd.DataFrame
        subgroup_performance() output for the "with_result" arm.
    df_without : pd.DataFrame
        subgroup_performance() output for the "without_result" arm.
    group_col : str
        The demographic variable to plot (e.g. "gender", "age_band").
    metric : str, default "f1"
    figures_dir : str

    Returns
    -------
    str
        Path to saved PNG.
    """
    os.makedirs(figures_dir, exist_ok=True)

    def _extract(df, gc):
        sub = df[df["group_col"] == gc][["group_value", metric]].set_index("group_value")
        return sub[metric]

    vals_a = _extract(df_with, group_col)
    vals_b = _extract(df_without, group_col)

    all_groups = sorted(set(vals_a.index) | set(vals_b.index), key=str)
    x = np.arange(len(all_groups))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(8, len(all_groups) * 1.5), 5))
    a_vals = [float(vals_a.get(g, np.nan)) for g in all_groups]
    b_vals = [float(vals_b.get(g, np.nan)) for g in all_groups]

    ax.bar(x - width/2, a_vals, width, label="Exp A (with result)",
           color="#d73027", alpha=0.85, edgecolor="white")
    ax.bar(x + width/2, b_vals, width, label="Exp B (without result)",
           color="#4575b4", alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(all_groups, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric.replace("_", " ").upper(), fontsize=11)
    ax.set_xlabel(group_col.replace("_", " ").title(), fontsize=11)
    ax.set_title(
        f"Stage 8 Fairness: {metric.upper()} by {group_col.replace('_',' ').title()}\n"
        f"Exp A (with leakage) vs Exp B (without result)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (av, bv) in enumerate(zip(a_vals, b_vals)):
        if not np.isnan(av):
            ax.text(i - width/2, av + 0.01, f"{av:.3f}", ha="center", va="bottom", fontsize=8, color="#d73027")
        if not np.isnan(bv):
            ax.text(i + width/2, bv + 0.01, f"{bv:.3f}", ha="center", va="bottom", fontsize=8, color="#4575b4")

    plt.tight_layout()
    fname = os.path.join(figures_dir, f"fairness_{group_col}_{metric}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Fairness plot saved → {fname}")
    return fname


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_full_fairness_analysis(
    model_with,
    model_without,
    X_test_with: np.ndarray,
    X_test_without: np.ndarray,
    y_test_with,
    y_test_without,
    X_test_raw_with: pd.DataFrame,
    X_test_raw_without: pd.DataFrame,
    results_dir: str = "results",
    figures_dir: str = "figures",
) -> dict:
    """
    Full Stage 8 pipeline:
      1. Build group label arrays from raw (pre-preprocessed) test DataFrames
      2. Run subgroup_performance() for gender, age_band, and ethnicity
      3. Compute fairness gap report
      4. Save plots and CSV

    Parameters
    ----------
    model_with : fitted model
        StackingEnsemble trained on the "with_result" feature set.
    model_without : fitted model
        StackingEnsemble trained on the "without_result" feature set.
    X_test_with : np.ndarray
        Preprocessed test features for the "with_result" arm.
    X_test_without : np.ndarray
        Preprocessed test features for the "without_result" arm.
    y_test_with, y_test_without : array-like
        True labels (must correspond to the same samples if the split is
        the same, which it is since both arms use the same random seed).
    X_test_raw_with : pd.DataFrame
        Original (pre-drop, pre-preprocess) test DataFrame with demographic columns.
    X_test_raw_without : pd.DataFrame
        Same for the without_result arm (same rows, possibly different cols).
    results_dir, figures_dir : str

    Returns
    -------
    dict
        {\"subgroup_df\": pd.DataFrame, \"gap_df\": pd.DataFrame,
         \"subgroup_csv\": str, \"gap_csv\": str}
    """
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    all_subgroup_rows = []
    GROUP_COLS = []

    # -- Gender -----------------------------------------------------------
    for raw_df, model, X_test, y_test, exp_name in [
        (X_test_raw_with, model_with, X_test_with, y_test_with, "with_result"),
        (X_test_raw_without, model_without, X_test_without, y_test_without, "without_result"),
    ]:
        gender_col = next((c for c in raw_df.columns if "gender" in c.lower()), None)
        if gender_col:
            labels = raw_df[gender_col].values
            df_g = subgroup_performance(
                model, X_test, y_test, labels, "gender", exp_name
            )
            all_subgroup_rows.append(df_g)
            if "gender" not in GROUP_COLS:
                GROUP_COLS.append("gender")

        # -- Age band -------------------------------------------------------
        age_col = next((c for c in raw_df.columns if raw_df[c].name.lower() in ("age",)), None)
        if age_col is None:
            age_col = next((c for c in raw_df.columns if "age" == c.lower()), None)
        if age_col and pd.api.types.is_numeric_dtype(pd.to_numeric(raw_df[age_col], errors="coerce")):
            age_numeric = pd.to_numeric(raw_df[age_col], errors="coerce")
            age_band = pd.cut(
                age_numeric,
                bins=[0, 18, 30, 45, 60, 120],
                labels=["<18", "18-29", "30-44", "45-59", "60+"],
            ).astype(str)
            df_a = subgroup_performance(
                model, X_test, y_test, age_band.values, "age_band", exp_name
            )
            all_subgroup_rows.append(df_a)
            if "age_band" not in GROUP_COLS:
                GROUP_COLS.append("age_band")

        # -- Ethnicity (top groups only) ------------------------------------
        eth_col = next((c for c in raw_df.columns if "ethni" in c.lower()), None)
        if eth_col:
            labels_eth = raw_df[eth_col].fillna("Unknown").values
            df_e = subgroup_performance(
                model, X_test, y_test, labels_eth, "ethnicity", exp_name,
                min_group_size=8,
            )
            all_subgroup_rows.append(df_e)
            if "ethnicity" not in GROUP_COLS:
                GROUP_COLS.append("ethnicity")

    if not all_subgroup_rows:
        print("WARNING: No subgroup rows produced — check demographic column names.")
        return {}

    subgroup_df = pd.concat(all_subgroup_rows, ignore_index=True)
    gap_df = fairness_gap_report(subgroup_df)

    # Save CSVs
    subgroup_csv = os.path.join(results_dir, "stage8_subgroup_metrics.csv")
    gap_csv = os.path.join(results_dir, "stage8_fairness_gaps.csv")
    subgroup_df.to_csv(subgroup_csv, index=False)
    gap_df.to_csv(gap_csv, index=False)
    print(f"Stage 8 subgroup metrics → {subgroup_csv}")
    print(f"Stage 8 fairness gaps   → {gap_csv}")

    # Save plots
    df_with_all = subgroup_df[subgroup_df["experiment"] == "with_result"]
    df_without_all = subgroup_df[subgroup_df["experiment"] == "without_result"]
    for gc in GROUP_COLS:
        for metric in ["f1", "balanced_accuracy"]:
            try:
                plot_fairness_bars(df_with_all, df_without_all, gc, metric, figures_dir)
            except Exception as e:
                print(f"  [fairness] Plot failed for {gc}/{metric}: {e}")

    return {
        "subgroup_df": subgroup_df,
        "gap_df": gap_df,
        "subgroup_csv": subgroup_csv,
        "gap_csv": gap_csv,
    }
