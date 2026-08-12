"""
explainability.py

Stage 7: SHAP-based global and local explainability for the ASD Screening
Hybrid ML Framework.

This module implements:
  - generate_shap_explanations()  : compute SHAP values for a fitted model
  - plot_shap_summary()           : beeswarm + bar global importance plots
  - plot_shap_waterfall()         : local single-prediction waterfall
  - plot_shap_dependence()        : dependence plot for a top feature
  - compare_shap_arms()           : rank-change figure between Exp A and Exp B
  - shap_feature_importance_df()  : tidy DataFrame of mean |SHAP| per feature

Important reporting conventions:
  - All output is phrased as "contribution to model prediction", NOT as a
    causal claim about autism etiology (per clinical-ML ethics guidelines).
  - When reporting Experiment A vs B SHAP differences, explicitly note that
    Exp A SHAP values reflect model reliance on leakage-derived features.

Usage
-----
    from src.explainability import generate_shap_explanations, plot_shap_summary
    result = generate_shap_explanations(fitted_model, X_train_arr, X_test_arr,
                                        feature_names, "with_result", figures_dir)
    plot_shap_summary(result, figures_dir)
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for file output
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_core_estimator(model):
    """
    Unwrap an imblearn Pipeline (SMOTE + clf) to its underlying classifier,
    since SHAP explainers need the raw estimator, not the pipeline.
    Returns the model itself if it is not a Pipeline.
    """
    # imblearn Pipeline
    try:
        from imblearn.pipeline import Pipeline as ImbPipeline
        if isinstance(model, ImbPipeline):
            return model.named_steps["clf"]
    except ImportError:
        pass
    # sklearn Pipeline
    from sklearn.pipeline import Pipeline as SkPipeline
    if isinstance(model, SkPipeline):
        return model.steps[-1][1]
    return model


def _is_tree_model(estimator):
    """Return True if the estimator supports SHAP TreeExplainer."""
    tree_types = (
        "RandomForestClassifier",
        "GradientBoostingClassifier",
        "DecisionTreeClassifier",
        "AdaBoostClassifier",
        "ExtraTreesClassifier",
        "XGBClassifier",
        "LGBMClassifier",
        "StackingClassifier",   # meta-learner may not be a tree, but RF/XGB base learners are
    )
    return type(estimator).__name__ in tree_types


def _safe_feature_names(feature_names, n_features):
    """Return feature_names if length matches, else generate generic names."""
    if feature_names is not None and len(feature_names) == n_features:
        return list(feature_names)
    return [f"feature_{i}" for i in range(n_features)]


# ---------------------------------------------------------------------------
# Core SHAP computation
# ---------------------------------------------------------------------------

def generate_shap_explanations(
    model,
    X_train,
    X_test,
    feature_names=None,
    experiment_name: str = "unknown",
    figures_dir: str = "figures",
    max_background_samples: int = 100,
    max_explain_samples: int = 200,
    random_seed: int = 42,
) -> dict:
    """
    Compute SHAP values for a fitted model on the test set.

    Uses TreeExplainer for tree/ensemble models (fast, exact for trees)
    and KernelExplainer with a summarised background for all others.

    Parameters
    ----------
    model : fitted sklearn-compatible estimator or imblearn Pipeline
        The model to explain. Unwrapped automatically if it is a Pipeline.
    X_train : array-like, shape (n_train, n_features)
        Training data — used as background distribution for KernelExplainer.
    X_test : array-like, shape (n_test, n_features)
        Test data — SHAP values are computed for these samples.
    feature_names : list of str, optional
        Feature names. Must match n_features. Auto-generated if None or mismatched.
    experiment_name : str
        "with_result" or "without_result" — used in plot titles / filenames.
    figures_dir : str
        Directory to save plots.
    max_background_samples : int, default 100
        For KernelExplainer: cap background to this many rows (shap.kmeans
        used for larger training sets).
    max_explain_samples : int, default 200
        Cap the test set for SHAP computation to this many rows for speed.
    random_seed : int, default 42

    Returns
    -------
    dict with keys:
        "shap_values"       : np.ndarray, shape (n_explain, n_features) — positive class SHAP
        "expected_value"    : float
        "X_explain"         : np.ndarray — the subset of X_test that was explained
        "feature_names"     : list of str
        "experiment_name"   : str
        "explainer_type"    : "tree" or "kernel"
        "importance_df"     : pd.DataFrame — mean |SHAP| per feature, sorted desc
    """
    try:
        import shap
    except ImportError:
        raise ImportError(
            "shap is not installed. Run: pip install shap"
        )

    os.makedirs(figures_dir, exist_ok=True)

    X_train_arr = np.array(X_train)
    X_test_arr = np.array(X_test)

    n_features = X_train_arr.shape[1]
    feat_names = _safe_feature_names(feature_names, n_features)

    # Sub-sample test set for speed
    rng = np.random.RandomState(random_seed)
    n_explain = min(max_explain_samples, X_test_arr.shape[0])
    idx = rng.choice(X_test_arr.shape[0], size=n_explain, replace=False)
    X_explain = X_test_arr[idx]

    core_est = _get_core_estimator(model)

    # ---- Choose explainer ------------------------------------------------
    if _is_tree_model(core_est):
        try:
            explainer = shap.TreeExplainer(core_est)
            raw = explainer.shap_values(X_explain)
            # For binary classifiers shap_values returns list of 2 arrays
            if isinstance(raw, list) and len(raw) == 2:
                shap_values = raw[1]          # positive class
            else:
                shap_values = np.array(raw)
                if shap_values.ndim == 3:
                    shap_values = shap_values[:, :, 1]
            expected_value = (
                explainer.expected_value[1]
                if isinstance(explainer.expected_value, (list, np.ndarray))
                else float(explainer.expected_value)
            )
            explainer_type = "tree"
            print(f"[{experiment_name}] TreeExplainer OK — {n_explain} samples explained.")
        except Exception as e:
            print(f"[{experiment_name}] TreeExplainer failed ({e}), falling back to KernelExplainer.")
            _is_tree = False
        else:
            _is_tree = True
    else:
        _is_tree = False

    if not _is_tree:
        # KernelExplainer with a background summary
        n_bg = min(max_background_samples, X_train_arr.shape[0])
        background = shap.kmeans(X_train_arr, min(50, n_bg))

        if hasattr(core_est, "predict_proba"):
            def predict_fn(X):
                return core_est.predict_proba(X)[:, 1]
        else:
            predict_fn = core_est.predict

        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(X_explain, nsamples=100, silent=True)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]
        expected_value = float(explainer.expected_value)
        explainer_type = "kernel"
        print(f"[{experiment_name}] KernelExplainer OK — {n_explain} samples explained.")

    shap_values = np.array(shap_values)

    # ---- Importance DataFrame -------------------------------------------
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    importance_df = pd.DataFrame({
        "feature": feat_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance_df["rank"] = importance_df.index + 1

    print(f"[{experiment_name}] Top-5 features by |SHAP|:")
    for _, row in importance_df.head(5).iterrows():
        print(f"  {int(row['rank'])}. {row['feature']}: {row['mean_abs_shap']:.4f}")

    return {
        "shap_values": shap_values,
        "expected_value": expected_value,
        "X_explain": X_explain,
        "feature_names": feat_names,
        "experiment_name": experiment_name,
        "explainer_type": explainer_type,
        "importance_df": importance_df,
        "explainer": explainer,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_shap_summary(
    shap_result: dict,
    figures_dir: str = "figures",
    top_n: int = 15,
) -> str:
    """
    Save a SHAP beeswarm summary plot (global feature importance, positive class).

    Parameters
    ----------
    shap_result : dict
        Output of generate_shap_explanations().
    figures_dir : str
        Directory to save the figure.
    top_n : int, default 15
        Number of top features to display.

    Returns
    -------
    str
        Path to saved PNG.
    """
    try:
        import shap
    except ImportError:
        raise ImportError("shap not installed.")

    exp_name = shap_result["experiment_name"]
    shap_values = shap_result["shap_values"]
    X_explain = shap_result["X_explain"]
    feat_names = shap_result["feature_names"]

    os.makedirs(figures_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        f"SHAP Global Feature Importance — {exp_name.replace('_', ' ').title()}",
        fontsize=14, fontweight="bold", y=1.01,
    )

    # --- Bar plot (mean |SHAP|) ------------------------------------------
    imp_df = shap_result["importance_df"].head(top_n)
    ax = axes[0]
    bars = ax.barh(
        imp_df["feature"][::-1],
        imp_df["mean_abs_shap"][::-1],
        color="#4C72B0",
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_xlabel("Mean |SHAP value|", fontsize=11)
    ax.set_title("Feature Importance (mean |SHAP|)", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Beeswarm-style dot plot ----------------------------------------
    ax2 = axes[1]
    top_features = imp_df["feature"].tolist()
    top_idx = [feat_names.index(f) for f in top_features if f in feat_names]
    sv_top = shap_values[:, top_idx]
    x_top = X_explain[:, top_idx]

    for i, (feat, col_idx) in enumerate(zip(top_features[::-1], top_idx[::-1])):
        sv = sv_top[:, top_features[::-1].index(feat)]
        xv = x_top[:, top_features[::-1].index(feat)]
        # Normalise feature values to [0,1] for colour
        xv_norm = (xv - xv.min()) / (xv.max() - xv.min() + 1e-9)
        colors = plt.cm.RdBu_r(xv_norm)
        jitter = np.random.RandomState(42).uniform(-0.2, 0.2, size=len(sv))
        ax2.scatter(sv, [i + jitter[j] for j in range(len(sv))],
                    c=colors, alpha=0.6, s=10, linewidths=0)

    ax2.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_yticks(range(len(top_features)))
    ax2.set_yticklabels(top_features[::-1], fontsize=9)
    ax2.set_xlabel("SHAP value (impact on model output)", fontsize=11)
    ax2.set_title("SHAP Beeswarm — Feature Effects", fontsize=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Colorbar legend
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.025, pad=0.04)
    cbar.set_label("Feature value\n(low → high)", fontsize=9)

    plt.tight_layout()
    fname = os.path.join(figures_dir, f"shap_summary_{exp_name}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[{exp_name}] SHAP summary saved → {fname}")
    return fname


def plot_shap_waterfall(
    shap_result: dict,
    sample_idx: int = 0,
    figures_dir: str = "figures",
    top_n: int = 10,
) -> str:
    """
    Save a SHAP waterfall plot for a single test-set prediction.

    Parameters
    ----------
    shap_result : dict
        Output of generate_shap_explanations().
    sample_idx : int, default 0
        Index into X_explain of the sample to explain.
    figures_dir : str
    top_n : int, default 10
        Show at most top_n features.

    Returns
    -------
    str
        Path to saved PNG.
    """
    exp_name = shap_result["experiment_name"]
    shap_values = shap_result["shap_values"]
    feat_names = shap_result["feature_names"]
    expected_value = shap_result["expected_value"]

    os.makedirs(figures_dir, exist_ok=True)

    sv = shap_values[sample_idx]
    pred_output = expected_value + np.sum(sv)

    # Sort by absolute SHAP for top_n display
    order = np.argsort(np.abs(sv))[::-1][:top_n]
    sv_top = sv[order]
    fn_top = [feat_names[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#d73027" if v > 0 else "#4575b4" for v in sv_top[::-1]]
    ax.barh(range(len(fn_top)), sv_top[::-1], color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(fn_top)))
    ax.set_yticklabels(fn_top[::-1], fontsize=9)
    ax.set_xlabel("SHAP value (contribution to log-odds)", fontsize=11)
    ax.set_title(
        f"Local Explanation — Sample #{sample_idx} | {exp_name.replace('_',' ').title()}\n"
        f"E[f(x)] = {expected_value:.3f}   →   f(x) = {pred_output:.3f}",
        fontsize=11,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    red_patch = mpatches.Patch(color="#d73027", label="Increases prediction (→ ASD)")
    blue_patch = mpatches.Patch(color="#4575b4", label="Decreases prediction (→ non-ASD)")
    ax.legend(handles=[red_patch, blue_patch], loc="lower right", fontsize=9)

    plt.tight_layout()
    fname = os.path.join(figures_dir, f"shap_waterfall_{exp_name}_sample{sample_idx}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[{exp_name}] SHAP waterfall saved → {fname}")
    return fname


def compare_shap_arms(
    result_a: dict,
    result_b: dict,
    figures_dir: str = "figures",
    top_n: int = 10,
) -> str:
    """
    Plot the SHAP feature-importance rank shift between Experiment A and B.

    This is the RQ2 figure: it shows which features the model relies on
    changes once the leakage-derived `result` column is removed.

    Parameters
    ----------
    result_a : dict
        Output of generate_shap_explanations() for the "with_result" arm.
    result_b : dict
        Output of generate_shap_explanations() for the "without_result" arm.
    figures_dir : str
    top_n : int, default 10
        Number of top features (union of both arms) to display.

    Returns
    -------
    str
        Path to saved PNG.
    """
    os.makedirs(figures_dir, exist_ok=True)

    imp_a = result_a["importance_df"].set_index("feature")["mean_abs_shap"]
    imp_b = result_b["importance_df"].set_index("feature")["mean_abs_shap"]

    all_features = list(dict.fromkeys(
        result_a["importance_df"]["feature"].tolist()[:top_n] +
        result_b["importance_df"]["feature"].tolist()[:top_n]
    ))[:top_n]

    vals_a = [float(imp_a.get(f, 0)) for f in all_features]
    vals_b = [float(imp_b.get(f, 0)) for f in all_features]

    x = np.arange(len(all_features))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 6))
    bars_a = ax.bar(x - width/2, vals_a, width, label="Exp A (with result — leaky)",
                    color="#d73027", alpha=0.85, edgecolor="white")
    bars_b = ax.bar(x + width/2, vals_b, width, label="Exp B (without result — honest)",
                    color="#4575b4", alpha=0.85, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(all_features, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Mean |SHAP value| (global importance)", fontsize=11)
    ax.set_title(
        "RQ2: SHAP Feature Importance Shift — Exp A vs Exp B\n"
        "(Removing `result` changes what the model explains)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    plt.tight_layout()
    fname = os.path.join(figures_dir, "shap_comparison_arms.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"SHAP arm comparison saved → {fname}")
    return fname


def shap_feature_importance_df(shap_result: dict) -> pd.DataFrame:
    """
    Return a tidy DataFrame of mean |SHAP| per feature, sorted descending.

    Parameters
    ----------
    shap_result : dict
        Output of generate_shap_explanations().

    Returns
    -------
    pd.DataFrame
        Columns: ["rank", "feature", "mean_abs_shap", "experiment"]
    """
    df = shap_result["importance_df"].copy()
    df["experiment"] = shap_result["experiment_name"]
    return df[["rank", "feature", "mean_abs_shap", "experiment"]]


def plot_shap_dependence(
    shap_result: dict,
    feature_name: str,
    figures_dir: str = "figures",
    interaction_feature: str = None,
) -> str:
    """
    SHAP dependence plot for a single feature — shows how that feature's
    contribution varies with its value.

    Parameters
    ----------
    shap_result : dict
        Output of generate_shap_explanations().
    feature_name : str
        Feature to plot (must be in shap_result["feature_names"]).
    figures_dir : str
    interaction_feature : str, optional
        If given, colour points by this feature's value.

    Returns
    -------
    str
        Path to saved PNG.
    """
    feat_names = shap_result["feature_names"]
    if feature_name not in feat_names:
        raise ValueError(f"Feature '{feature_name}' not in feature_names list.")

    exp_name = shap_result["experiment_name"]
    fi = feat_names.index(feature_name)
    sv = shap_result["shap_values"][:, fi]
    xv = shap_result["X_explain"][:, fi]

    color_values = xv
    cmap = "coolwarm"
    cbar_label = feature_name
    if interaction_feature and interaction_feature in feat_names:
        ii = feat_names.index(interaction_feature)
        color_values = shap_result["X_explain"][:, ii]
        cbar_label = interaction_feature

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(xv, sv, c=color_values, cmap=cmap, alpha=0.7, s=20, linewidths=0)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel(f"{feature_name} (feature value)", fontsize=11)
    ax.set_ylabel(f"SHAP value for {feature_name}", fontsize=11)
    ax.set_title(
        f"SHAP Dependence: {feature_name} | {exp_name.replace('_',' ').title()}",
        fontsize=12,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(cbar_label, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    safe_name = feature_name.replace("/", "_").replace(" ", "_")
    fname = os.path.join(figures_dir, f"shap_dependence_{safe_name}_{exp_name}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[{exp_name}] SHAP dependence ({feature_name}) saved → {fname}")
    return fname
