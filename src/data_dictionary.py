"""
data_dictionary.py

Builds the documented data dictionary for the Autism Screening Adult
dataset, including explicit notes on sensitive attributes and the
known leakage risk from `result` (the AQ-10 total score).
"""

import pandas as pd


def build_data_dictionary(target_col: str) -> pd.DataFrame:
    """
    Construct the project's data dictionary as a DataFrame.

    Parameters
    ----------
    target_col : str
        Name of the (possibly auto-corrected) target column.

    Returns
    -------
    pandas.DataFrame
        One row per feature with type, description, and a sensitivity flag.
    """
    rows = [
        {"feature": "A1_Score..A10_Score", "type": "Binary (0/1)",
         "description": "AQ-10 screening item responses (behavioral)", "sensitive": False},
        {"feature": "age", "type": "Numeric",
         "description": "Respondent age in years", "sensitive": True},
        {"feature": "gender", "type": "Categorical",
         "description": "Respondent gender", "sensitive": True},
        {"feature": "ethnicity", "type": "Categorical",
         "description": "Self-reported ethnicity", "sensitive": True},
        {"feature": "jaundice", "type": "Binary",
         "description": "Born with jaundice (yes/no)", "sensitive": False},
        {"feature": "austim", "type": "Binary",
         "description": ("Family member with autism (yes/no) — possible leakage-adjacent "
                          "proxy, analyzed separately from purely behavioral features"),
         "sensitive": False},
        {"feature": "contry_of_res", "type": "Categorical",
         "description": "Country of residence", "sensitive": True},
        {"feature": "used_app_before", "type": "Binary",
         "description": "Used a screening app before", "sensitive": False},
        {"feature": "result", "type": "Numeric",
         "description": ("AQ-10 total score — DERIVED FROM A1-A10, high leakage risk if the "
                          "target itself is threshold-derived from this score; tested with "
                          "and without in the ablation study"),
         "sensitive": False},
        {"feature": "age_desc", "type": "Categorical",
         "description": "Age bracket description (often constant for the adult subset)", "sensitive": False},
        {"feature": "relation", "type": "Categorical",
         "description": "Who completed the questionnaire (self/parent/relative)", "sensitive": False},
        {"feature": target_col, "type": "Binary (target)",
         "description": ("Screening-instrument-derived label: ASD traits detected / not "
                          "detected. NOT a clinical diagnosis."),
         "sensitive": False},
    ]
    return pd.DataFrame(rows)
