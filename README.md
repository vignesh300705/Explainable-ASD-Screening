# Explainable Hybrid Machine Learning Framework for ASD Screening Using Behavioral Features

Academic research project: a leakage-safe, explainable hybrid (stacking) ensemble for ASD
*screening* risk classification, benchmarked against strong individual baselines with formal
statistical validation and SHAP-based interpretability.

> **Not a diagnostic tool.** This project produces a research screening/decision-support model.
> It does not diagnose autism and should not be used clinically.

## Project status

| Stage | Description | Status |
|---|---|---|
| 1 | Dataset, research formulation, EDA | **Done** |
| 2 | Preprocessing + feature engineering | Pending (`src/preprocessing.py`, `src/feature_engineering.py` are stubs) |
| 3 | Baseline models | Pending (`src/models.py` stub) |
| 4 | Hybrid ensemble model | Pending |
| 5 | Hyperparameter optimization | Pending |
| 6 | Evaluation | Pending (`src/evaluation.py` stub) |
| 7 | Explainability (SHAP) | Pending (`src/explainability.py` stub) |
| 8 | Fairness + ablation | Pending |
| 9 | Final results + statistical validation | Pending |
| 10 | IEEE paper | Pending |

## Folder structure

```
ASD_Explainable_Hybrid_ML/
│
├── data/                       # place dataset.csv here for local/offline loading
├── notebooks/
│   └── ASD_Hybrid_XAI_Research.ipynb   # Stage 1 notebook, imports from src/
├── src/
│   ├── config.py                # seeds, paths, project-wide config
│   ├── data_loader.py           # auto-download / manual-upload / local-path loading
│   ├── validation.py            # structural checks, missing-value & duplicate reports
│   ├── data_dictionary.py       # documented feature list incl. sensitive attrs & leakage notes
│   ├── visualization.py         # EDA figures (Stage 1); extended in later stages
│   ├── preprocessing.py         # STUB — Stage 2
│   ├── feature_engineering.py   # STUB — Stage 2
│   ├── models.py                # STUB — Stages 3-5
│   ├── evaluation.py            # STUB — Stage 6
│   └── explainability.py        # STUB — Stage 7
├── models/                      # trained model artifacts (.pkl via joblib)
├── results/                     # CSV result tables, data dictionary
├── figures/                     # publication-quality PNG/PDF figures
├── requirements.txt
└── README.md
```

## Dataset

**UCI Autism Screening Adult** (Thabtah, 2017), DOI [10.24432/C5F019](https://doi.org/10.24432/C5F019),
CC BY 4.0. ~704 instances, 21 attributes: AQ-10 behavioral items (`A1_Score`–`A10_Score`), demographics
(`age`, `gender`, `ethnicity`, `contry_of_res`), and screening metadata (`jaundice`, `austim`,
`used_app_before`, `result`, `relation`). Target: `Class/ASD` (screening-instrument label, not a
clinical diagnosis).

**Known leakage risk:** `result` is the arithmetic sum of the `A1`–`A10` items, and the target is
often threshold-derived from it — models are evaluated with and without `result` in later ablation
experiments (see Stage 8 plan).

## How to run (Google Colab)

1. Open Colab, create/rename a notebook, or upload `notebooks/ASD_Hybrid_XAI_Research.ipynb` directly.
2. Also upload the `src/` folder (or clone the whole repo) into the Colab working directory so
   Cell 0's `sys.path` bootstrap can find it — or run:
   ```python
   !git clone <your-repo-url>
   %cd ASD_Explainable_Hybrid_ML/notebooks
   ```
3. Run cells sequentially. Cell 6 tries `data/dataset.csv` first, then an automatic UCI download,
   then a manual-upload widget as a last resort.
4. Review the validation report, missing-value report, and imbalance ratio printed in Cells 7/10/12
   before proceeding to Stage 2.

## Reproducibility

All randomness is seeded via `config.set_global_seeds(RANDOM_SEED=42)`. Library versions used should
be captured from Cell 3's printed output and recorded verbatim in the paper's Experimental Setup
section.

## Research integrity notes

- No fabricated results, dataset statistics, or citations.
- All preprocessing that learns from data is fit on training folds only.
- SMOTE/oversampling (Stage 2+) is applied inside training folds only, never before the split.
- Hyperparameter tuning uses cross-validation only; the test set stays untouched until final evaluation.
- SHAP results are reported as "feature contribution to model prediction," never as causal claims.
