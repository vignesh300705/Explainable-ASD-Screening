"""
data_loader.py

Handles dataset acquisition for the ASD Screening project.

Two loading paths are supported:
  1. load_data_auto()   - automatic download via the `ucimlrepo` package
  2. load_data_manual() - Google Colab file-upload fallback

load_data() tries (1) first and falls back to (2). This module never
fabricates data: if neither path succeeds, it raises an explicit error.
"""

import pandas as pd


def load_data_auto():
    """
    Attempt automatic download of the UCI Autism Screening Adult dataset.

    Returns
    -------
    pandas.DataFrame or None
        The raw, unmodified dataset if the download succeeds, otherwise None.
    """
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=426)  # Autism Screening Adult
        X = dataset.data.features
        y = dataset.data.targets
        df = pd.concat([X, y], axis=1)
        print("Automatic download via ucimlrepo succeeded.")
        print(
            "Variable metadata:\n",
            dataset.variables[["name", "role", "type", "description"]].to_string(index=False),
        )
        return df
    except Exception as e:
        print(f"Automatic download failed: {e}")
        return None


def load_data_manual():
    """
    Fallback loader: prompts a manual CSV upload through Colab's file picker.
    Only works inside a Google Colab runtime.

    Returns
    -------
    pandas.DataFrame
        The uploaded dataset.

    Raises
    ------
    FileNotFoundError
        If no file is uploaded.
    RuntimeError
        If not running inside Google Colab.
    """
    try:
        from google.colab import files
    except ImportError as e:
        raise RuntimeError(
            "Manual upload fallback requires Google Colab. "
            "If running locally, place the CSV in the data/ directory and load it directly."
        ) from e

    print("Please upload the Autism Screening Adult CSV (UCI or Kaggle mirror export).")
    uploaded = files.upload()
    if not uploaded:
        raise FileNotFoundError("No file was uploaded.")
    filename = list(uploaded.keys())[0]
    df = pd.read_csv(filename)
    print(f"Loaded '{filename}' manually: {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def load_data_from_path(path: str):
    """
    Load the dataset from a local/mounted CSV path (e.g., data/dataset.csv).
    Useful when running outside Colab or when the file has already been
    placed in the project's data/ directory.

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        The loaded dataset.
    """
    df = pd.read_csv(path)
    print(f"Loaded '{path}' from disk: {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def load_data(local_path: str = None):
    """
    Load the ASD screening dataset using the priority order:
    local_path (if given) -> automatic UCI download -> manual Colab upload.

    Parameters
    ----------
    local_path : str, optional
        If provided and the file exists, load directly from this path
        (e.g., "data/dataset.csv") instead of attempting a download.

    Returns
    -------
    pandas.DataFrame
        Raw, unmodified dataset.
    """
    import os

    if local_path and os.path.exists(local_path):
        return load_data_from_path(local_path)

    df = load_data_auto()
    if df is None:
        print("Falling back to manual upload...")
        df = load_data_manual()
    return df
