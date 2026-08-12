"""
visualization.py

Publication-quality EDA and results visualizations.
Stage 1 implements the dataset/EDA figures (Figures 2-4).
Later stages will extend this module with model comparison, ROC/PR,
confusion matrix, SHAP, and fairness/ablation figures (Figures 5-13).
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 120


def plot_target_distribution(df: pd.DataFrame, target_col: str, save_path: str = None):
    """
    Figure 2: Bar chart of the target class distribution, with an
    imbalance-ratio printout.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset containing the target column.
    target_col : str
        Name of the binary target column.
    save_path : str, optional
        If given, the figure is saved to this path (PNG, 300 dpi).

    Returns
    -------
    float
        Imbalance ratio (majority_count / minority_count).
    """
    target_counts = df[target_col].value_counts()

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.countplot(x=df[target_col], ax=ax, hue=df[target_col], palette="viridis", legend=False)
    ax.set_title("Figure 2: Target Class Distribution")
    ax.set_xlabel("Screening Outcome")
    ax.set_ylabel("Count")
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()

    return float(target_counts.max() / target_counts.min())


def plot_numeric_distributions(df: pd.DataFrame, numeric_cols: list, save_path: str = None):
    """
    Figure 3: Histogram + KDE for each numeric feature.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset.
    numeric_cols : list of str
        Numeric column names to plot.
    save_path : str, optional
        If given, saves the figure.

    Returns
    -------
    None
    """
    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(5 * len(numeric_cols), 4))
    if len(numeric_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, numeric_cols):
        sns.histplot(df[col], kde=True, ax=ax, color="steelblue")
        ax.set_title(f"Distribution: {col}")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_age_by_target(df: pd.DataFrame, target_col: str, save_path: str = None):
    """
    Boxplot of age by screening outcome.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset.
    target_col : str
        Target column name.
    save_path : str, optional
        If given, saves the figure.

    Returns
    -------
    None
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(x=target_col, y="age", data=df, ax=ax, hue=target_col, palette="Set2", legend=False)
    ax.set_title("Age Distribution by Screening Outcome")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def plot_correlation_matrix(df: pd.DataFrame, a_cols: list, target_col: str, save_path: str = None):
    """
    Figure 4: Correlation heatmap among AQ-10 item scores and the target.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset.
    a_cols : list of str
        AQ-10 item column names (A1_Score..A10_Score).
    target_col : str
        Target column name (will be numerically encoded for correlation).
    save_path : str, optional
        If given, saves the figure.

    Returns
    -------
    pandas.DataFrame
        The computed correlation matrix.
    """
    corr_df = df[a_cols].copy()
    corr_df["target_numeric"] = df[target_col].astype("category").cat.codes
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Figure 4: Correlation Matrix — AQ-10 Items and Target")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()

    return corr_matrix
