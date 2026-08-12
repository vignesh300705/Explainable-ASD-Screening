"""
config.py

Central project configuration and reproducibility setup for the
Explainable Hybrid ML Framework for ASD Screening project.

All stages import CONFIG and call set_global_seeds() so that every
run (baselines, hybrid model, CV, SHAP sampling, etc.) is reproducible.
"""

import os
import random
import numpy as np

RANDOM_SEED = 42

CONFIG = {
    "random_seed": RANDOM_SEED,
    "target_col": "Class/ASD",           # auto-corrected at runtime by validate_data() if needed
    "test_size": 0.2,
    "cv_folds": 5,
    "results_dir": "results",
    "figures_dir": "figures",
    "models_dir": "models",
    "data_dir": "data",
    "dataset_source": (
        "UCI ML Repository — Autism Screening Adult (Thabtah, 2017), "
        "DOI 10.24432/C5F019, CC BY 4.0"
    ),
}


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    """
    Fix random seeds across Python, NumPy, and the hash seed environment
    variable so that all downstream stochastic operations are reproducible.

    Parameters
    ----------
    seed : int
        Seed value to apply globally.

    Returns
    -------
    None
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_project_dirs(config: dict = CONFIG) -> None:
    """
    Create the results/figures/models/data directories if they don't exist.

    Parameters
    ----------
    config : dict
        Project configuration dictionary containing directory paths.

    Returns
    -------
    None
    """
    for key in ["results_dir", "figures_dir", "models_dir", "data_dir"]:
        os.makedirs(config[key], exist_ok=True)
