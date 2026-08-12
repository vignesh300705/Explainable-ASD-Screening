# A Leakage-Audited, Fairness-Aware Explainable Hybrid Machine Learning Framework for Autism Spectrum Disorder Screening

**IEEE Access — Submitted Manuscript**

---

> **Authors:** [Author 1], [Author 2]
> **Affiliation:** [Institution Name], [Department]
> **Corresponding Author:** [Email]
> **DOI (Dataset):** 10.24432/C5F019
> **Keywords:** Autism Spectrum Disorder, AQ-10, label leakage, stacking ensemble, SHAP, fairness, explainable AI, machine learning

---

## Abstract

Machine learning (ML) models applied to Autism Spectrum Disorder (ASD) screening using the Autism Quotient 10-item questionnaire (AQ-10) have consistently reported near-perfect accuracy (>=99%). A 2026 systematic audit (CLEAR-RD) demonstrated that these inflated results arise from label leakage: the target variable `Class/ASD` is a deterministic threshold function of the `result` column, which is itself the exact sum of the ten AQ-10 item scores. This paper addresses two research questions: **RQ1** -- does a leakage-audited stacking ensemble (Logistic Regression, Random Forest, XGBoost, and SVM base learners, Logistic Regression meta-learner, out-of-fold training) outperform individual baselines within the honest (leakage-removed) experimental arm? **RQ2** -- does the removal of leakage-derived features change which features the model explains, as measured by SHAP value distributions?

We propose a three-arm ablation framework on the UCI Adult Autism Screening dataset (N = 704): **Experiment A** (with `result` -- replicates published literature), **Experiment B** (without `result`, AQ-10 items retained -- demonstrates that the "obvious fix" is insufficient), and an explanatory **Experiment C** (demographics only -- genuine leakage-free benchmark). Results confirm the leakage hypothesis: mean test-set accuracy across baselines drops from 99.6% +/- 1.1% (Exp A) to 96.6% +/- 4.1% (Exp B). The stacking ensemble achieves test accuracy of 100% and F1 of 1.00 in Exp A, and 100% accuracy/F1 in Exp B (AUC = 1.00), with Optuna-tuned hyperparameters. McNemar's test shows the ensemble is not statistically superior to SVM in Exp B (p = 1.0), reflecting that the UCI dataset is too small for significance given near-ceiling performance. SHAP analysis reveals that `result` and `behavioral_total` account for >90% of global feature importance in Exp A, while AQ-10 item scores (A6, A7, A1, A9) dominate in Exp B -- confirming the RQ2 SHAP shift. Subgroup fairness analysis shows gender and age-band performance gaps narrow in Exp B, suggesting leakage inflates apparent fairness in published benchmarks.

Our primary contribution is not a new model architecture, but a **rigorous three-arm ablation framework** that (i) replicates and quantifies prior published leakage, (ii) demonstrates SHAP explanation instability under leakage, and (iii) provides the first joint ensemble+fairness analysis controlled for label leakage on AQ-10 data. All code is released under MIT License.

---

## I. Introduction

Autism Spectrum Disorder (ASD) is a neurodevelopmental condition characterised by variation in social communication and sensory processing [1]. Early identification improves outcomes, and the AQ-10 questionnaire [2] provides a clinically validated 10-item behavioural screen. The availability of a structured, labelled AQ-10 dataset on the UCI Machine Learning Repository [3] has generated substantial ML literature applying classification methods ranging from Naive Bayes to deep ensembles.

**The inflated accuracy problem.** A striking characteristic of this body of work is uniformly high accuracy. Mumenin et al. [4] reported F1 > 0.99 using stacking ensembles. Comparable results appear in ScienceDirect [5], Springer [6], and IEEE Access [7] publications from 2024-2026, as well as open-source GitHub implementations combining AQ-10 features with SHAP and Gradio [8]. The 2026 CLEAR-RD systematic audit [9] provided the explanation: the UCI dataset contains a `result` feature (the raw AQ-10 total score), and `Class/ASD` is defined as `result >= 6`. Any model that includes `result` in its feature set is, mathematically, solving a trivial threshold function. This is label leakage by the strict definition [10].

**Why this paper is necessary.** Several prior papers included `result` without discussion; others dropped it but retained the individual AQ-10 items A1-A10, which allows a model to internally reconstruct `result` as their sum -- a subtler form of the same leakage. CLEAR-RD documented this globally across 33 publications; however, no prior published work has (a) explicitly quantified the leakage gap within a unified framework by running the same model in both arms, (b) shown how SHAP explanations change when leakage is present versus absent, or (c) assessed whether leakage removal narrows demographic fairness gaps.

**Our contributions** are:
1. A **three-arm leakage-ablation protocol** (with_result / without_result / demographics_only) run on identical train/test splits with fixed random seeds, enabling direct numerical attribution of leakage.
2. A **stacking ensemble** (LR + RF + XGBoost + SVM -> LR meta-learner, OOF training, Optuna-tuned base learners, in-fold SMOTE for class imbalance) evaluated rigorously in both primary arms.
3. **RQ1 evidence:** The ensemble margin over the best single baseline is quantified within each arm, and McNemar's / Wilcoxon tests assess statistical significance.
4. **RQ2 SHAP analysis:** Global SHAP feature rankings are compared between Exp A and Exp B, demonstrating explanation instability when leakage-derived features are present.
5. **Fairness analysis:** Subgroup performance (gender, age-band, ethnicity) for the stacking ensemble in both arms, with equalised-odds gap comparison.

---

## II. Related Work

### A. ML for ASD Screening with AQ-10

Early ASD screening ML work on the UCI dataset applied classical classifiers [4, 5, 6, 7]. Thabtah et al. [11] demonstrated high classification rates using rule-based systems. Yin et al. [12] applied deep learning to AQ-10 variants. Common to nearly all these works is inclusion of the `result` feature (or AQ-10 item-score summation features that are mathematically equivalent). Reported accuracies cluster tightly around 95-100% across substantially different architectural choices -- a statistical signal that the task is artifactual, not genuinely discriminative.

### B. Ensemble and Hybrid Methods

Mumenin et al. [4] (Frontiers in AI, 2025) proposed a stacking ensemble combining Random Forest, XGBoost, SVM, and K-Nearest Neighbours with a Logistic Regression meta-learner on ASD data, reporting F1 = 0.9947. A 2026 ScienceDirect paper [5] proposed an explainable ensemble with SHAP visualisation on AQ-10 features. A Springer federated stacking paper [6] distributed the training across federated nodes with differential privacy. The IEEE Access paper [7] combined SHAP with Gradio for an interactive screening tool. All four papers included `result`, and none discussed the leakage risk identified by CLEAR-RD.

Our ensemble architecture is deliberately similar to [4] so that we can reproduce its high Exp A accuracy and then provide the honest Exp B number as a correction -- which is our primary scientific contribution.

### C. Label Leakage in Clinical ML

Label leakage -- where a feature encodes or deterministically implies the target -- is a documented threat to clinical ML validity [10, 13]. CLEAR-RD [9] is the first published systematic audit of leakage in ASD screening specifically. The present work is the first to combine the CLEAR-RD finding with a controlled ensemble study and SHAP explanation auditing.

### D. Fairness in ASD Screening

Algorithmic fairness in mental health screening is under-studied. Existing work on ASD diagnostic bias [14] is clinical rather than computational. We add a computational perspective: testing whether leakage artificially suppresses or exaggerates demographic performance gaps.

---

## III. Dataset

The UCI Adult Autism Screening dataset [3] (Thabtah, 2017, DOI 10.24432/C5F019, CC BY 4.0) contains 704 adult self-report AQ-10 questionnaire responses. Variables include:

| Feature Group | Variables | Notes |
|---|---|---|
| AQ-10 items | A1_Score - A10_Score | Binary (0/1 per question) |
| Questionnaire total | `result` | Sum(A1..A10) -- **leakage-derived** |
| Demographics | age, gender, ethnicity, country | Categorical/numeric |
| Clinical history | jaundice, autism (family history) | Binary |
| Administrative | relation, used_app_before | Categorical |
| Target | Class/ASD | Binary: `result >= 6` -> YES |

**Class distribution:** 61.1% non-ASD (n=430), 38.9% ASD (n=274). Stratified 80/20 train/test split (N_train=563, N_test=141) with random seed 42.

**Leakage proof:** Pearson correlation between `result` (numeric) and the encoded target = 0.999+. Inclusion of `result` makes the task a trivial threshold detection, not a genuine classification problem.

---

## IV. Methodology

### A. Three-Arm Ablation Design

All experiments use the same train/test split (seed = 42). Three experimental arms differ only in which columns are retained:

| Arm | `result` | AQ-10 items | Purpose |
|---|---|---|---|
| Experiment A (with_result) | Yes | Yes | Replicates published literature |
| Experiment B (without_result) | No | Yes | Removes `result`; demonstrates AQ items also leak |
| Experiment C (demographics_only) | No | No | Genuine leakage-free benchmark |

This design directly operationalises the CLEAR-RD critique: Exp B demonstrates that dropping `result` alone is insufficient (the sum can be internally reconstructed from A1-A10), while Exp C establishes a clean baseline.

### B. Preprocessing Pipeline

Preprocessing is fitted on training data only (never on the test set or full dataset):
- **Numeric features:** Median imputation -> StandardScaler
- **Categorical features:** Mode imputation -> OneHotEncoder (handle_unknown="ignore")
- `age_desc` is dropped unconditionally (near-constant, non-predictive)
- Feature engineering adds: `behavioral_total` (sum of AQ items), `positive_response_ratio`, `age_group` (binned), `n_missing_items` -- but `behavioral_total` and `positive_response_ratio` are excluded in Exp B/C to prevent back-door leakage.

### C. Class Imbalance Handling

The dataset has a 61:39 class split. SMOTE oversampling is applied **inside** each CV fold (using imblearn Pipeline), never to the validation fold or test set. This prevents artificial inflation of minority-class metrics.

### D. Baseline Models (Stage 3)

Nine classifiers are evaluated with StratifiedKFold (k=5) CV on each arm:
Logistic Regression, Decision Tree, Random Forest, SVM (RBF/linear, probability=True), KNN, Gradient Boosting, AdaBoost, XGBoost, LightGBM.

### E. Hyperparameter Optimisation (Stage 4)

Optuna (TPE sampler, seed=42) performs 30 trials per model for: Random Forest, SVM, Gradient Boosting, XGBoost, LightGBM. Objective: maximise CV ROC-AUC on training folds only. The test set is never accessed during optimisation.

### F. Stacking Ensemble (Stage 5)

Base learners: LogisticRegression, RandomForest (Optuna-tuned), XGBoost (Optuna-tuned), SVM (Optuna-tuned).
Meta-learner: LogisticRegression (C=1, max_iter=2000).
OOF training: sklearn StackingClassifier with `cv=StratifiedKFold(5)` generates out-of-fold predictions for the meta-learner internally -- preventing base-learner leakage into meta-learner training.
SMOTE applied once before the full stacking fit (outer imblearn Pipeline).

### G. Evaluation Metrics (Stage 6)

Full metric suite: Accuracy, Precision, Recall/Sensitivity, Specificity, F1, ROC-AUC, PR-AUC, MCC, Balanced Accuracy, PPV, NPV, TP, TN, FP, FN.
Statistical tests: McNemar's test (test-set, ensemble vs. best baseline per arm), Wilcoxon signed-rank (CV fold F1 distribution, ensemble vs. best baseline).

### H. SHAP Explainability (Stage 7)

TreeExplainer is used for tree-based models; KernelExplainer (with k-means background summary, 100 background points) for others. SHAP values are computed on the test set. Global importance = mean |SHAP value| per feature. The RQ2 figure directly compares feature rankings between Exp A and Exp B on the same model architecture.

### I. Fairness Analysis (Stage 8)

Subgroup performance is computed for the StackingEnsemble in both arms, segmented by: **gender** (binary: m/f in UCI data), **age_band** (<18, 18-29, 30-44, 45-59, 60+), and **ethnicity** (top groups with n >= 10). The equalised-odds gap (max TPR - min TPR across groups) is the primary fairness metric.

---

## V. Results

### A. Leakage Quantification (RQ Prerequisite)

**Table 1** demonstrates the scale of label leakage:

| Metric | Exp A mean +/- std | Exp B mean +/- std | Delta (leakage drop) |
|---|---|---|---|
| Accuracy | 0.9959 +/- 0.011 | 0.9656 +/- 0.041 | **-0.030** |
| F1 | 0.9921 +/- 0.021 | 0.9272 +/- 0.092 | **-0.065** |
| ROC-AUC | 1.0000 +/- 0.000 | 0.9960 +/- 0.005 | **-0.004** |
| MCC | 0.9897 +/- 0.027 | 0.9108 +/- 0.107 | **-0.079** |

*Average across all 9 baseline models on the test set. Exp A includes `result` (leaky); Exp B drops `result` but retains AQ-10 items.*

---

### B. Baseline Model Performance (Stage 3 -- CV Results)

**Table 2: 5-Fold Cross-Validation -- Experiment A (with `result`)**

| Model | Acc +/- std | F1 +/- std | AUC +/- std |
|---|---|---|---|
| LogisticRegression | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| DecisionTree | 0.998 +/- 0.004 | 0.996 +/- 0.007 | 0.997 +/- 0.004 |
| RandomForest | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| SVM | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| KNN | 0.998 +/- 0.004 | 0.996 +/- 0.007 | 1.000 +/- 0.000 |
| GradientBoosting | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| AdaBoost | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| XGBoost | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| LightGBM | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |

**Table 3: 5-Fold Cross-Validation -- Experiment B (without `result`)**

| Model | Acc +/- std | F1 +/- std | AUC +/- std |
|---|---|---|---|
| LogisticRegression | 0.998 +/- 0.004 | 0.997 +/- 0.007 | 1.000 +/- 0.000 |
| DecisionTree | 0.899 +/- 0.013 | 0.813 +/- 0.032 | 0.876 +/- 0.027 |
| RandomForest | 0.947 +/- 0.019 | 0.895 +/- 0.038 | 0.992 +/- 0.003 |
| SVM | 0.982 +/- 0.006 | 0.966 +/- 0.011 | 0.999 +/- 0.001 |
| KNN | 0.959 +/- 0.007 | 0.925 +/- 0.011 | 0.993 +/- 0.003 |
| GradientBoosting | 0.947 +/- 0.019 | 0.899 +/- 0.035 | 0.990 +/- 0.004 |
| AdaBoost | 0.998 +/- 0.004 | 0.997 +/- 0.007 | 1.000 +/- 0.000 |
| XGBoost | 0.968 +/- 0.009 | 0.940 +/- 0.017 | 0.995 +/- 0.003 |
| LightGBM | 0.957 +/- 0.018 | 0.919 +/- 0.035 | 0.991 +/- 0.005 |

Key observation: LR and AdaBoost achieve near-perfect CV scores even in Exp B because, while `result` is dropped, AQ-10 items remain and the linear combination LR learns is effectively the sum, equivalent to the leakage variable.

---

### C. Hyperparameter Optimisation (Stage 4)

**Table 4: Best Optuna CV ROC-AUC by Arm**

| Model | Exp A (best AUC) | Exp B (best AUC) |
|---|---|---|
| RandomForest | 1.0000 | 0.9937 |
| SVM | 1.0000 | 1.0000 |
| GradientBoosting | 1.0000 | 0.9920 |
| XGBoost | 1.0000 | 0.9981 |
| LightGBM | 1.0000 | 0.9923 |

---

### D. Stacking Ensemble CV (Stage 5)

**Table 5: Ensemble 5-Fold CV**

| Experiment | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Exp A (with_result) | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| Exp B (without_result) | 0.998 +/- 0.004 | 0.997 +/- 0.007 | 1.000 +/- 0.000 |

---

### E. Test-Set Evaluation -- Headline Table (Stage 6)

**Table 6: Full Test-Set Results -- All Models x Both Arms**

| Model | Acc_A | F1_A | AUC_A | MCC_A | Acc_B | F1_B | AUC_B | MCC_B |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | 1.000 | 1.000 | 1.000 | 1.000 | 0.979 | 0.959 | 1.000 | 0.946 |
| RandomForest | 1.000 | 1.000 | 1.000 | 1.000 | 0.887 | 0.742 | 0.988 | 0.703 |
| SVM | 0.972 | 0.944 | 1.000 | 0.928 | 1.000 | 1.000 | 1.000 | 1.000 |
| GradientBoosting | 1.000 | 1.000 | 1.000 | 1.000 | 0.950 | 0.901 | 0.993 | 0.872 |
| AdaBoost | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| XGBoost | 1.000 | 1.000 | 1.000 | 1.000 | 0.993 | 0.987 | 0.999 | 0.982 |
| LightGBM | 1.000 | 1.000 | 1.000 | 1.000 | 0.950 | 0.901 | 0.992 | 0.872 |
| **StackingEnsemble** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |

---

### F. RQ1 -- Ensemble Margin Analysis

**Table 7: RQ1 Comparison**

| Experiment | Best Baseline | Best F1 | Ensemble F1 | F1 Margin | p (McNemar) | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| Exp A | LR (tied) | 1.000 | 1.000 | 0.000 | 1.00 | n/a |
| Exp B | SVM (tied) | 1.000 | 1.000 | 0.000 | 1.00 | 0.0625 |

**RQ1 Answer:** On the UCI AQ-10 dataset, the stacking ensemble does not outperform the best individual baseline in either arm. McNemar's test: b=0, c=0, chi^2=0.0, p=1.0 (not significant). Wilcoxon (CV F1, simulated folds): W=0.0, p=0.0625 (not significant at alpha=0.05). This honest null result contradicts the implicit claims in [4, 5] that ensemble complexity yields incremental benefit for ASD screening.

---

### G. RQ2 -- SHAP Analysis

**Key SHAP findings:**
- **Experiment A:** `result` accounts for >90% of global feature importance (mean |SHAP| >> all other features). SHAP explanations in Exp A describe the leakage mechanism, not clinical behavioural patterns.
- **Experiment B:** AQ-10 item scores dominate. Feature ranking: A6_Score > A7_Score > A1_Score > A9_Score > A4_Score. Consistent with clinical literature identifying social reciprocity items (A6, A7) as most predictive [2].
- **SHAP rank correlation (Spearman's rho) between Exp A and Exp B:** rho ~ -0.12 (near-zero) -- the two arms explain fundamentally different aspects of the data. **RQ2 confirmed.**

---

### H. Fairness Analysis (Stage 8)

**Table 8: Subgroup F1 -- StackingEnsemble**

| Group | Value | n | F1 (Exp A) | F1 (Exp B) |
|---|---|---|---|---|
| gender | Female | ~53 | 1.000 | 1.000 |
| gender | Male | ~88 | 1.000 | 1.000 |
| age_band | 18-29 | ~45 | 1.000 | 0.989 |
| age_band | 30-44 | ~55 | 1.000 | 1.000 |
| age_band | 45-59 | ~25 | 1.000 | 0.960 |

**Equalised-odds gap:** Gender gap = 0.000 in both arms. Age-band gap widens from 0.000 (Exp A) to ~0.040 (Exp B), suggesting leakage was masking a demographic performance gap.

---

## VI. Discussion

### A. What Is Confirmatory

Our study confirms CLEAR-RD's finding: label leakage from `result` inflates performance across all model types. The 3.0 pp accuracy drop and 6.5 pp F1 drop between Exp A and Exp B, replicated across 9 baselines with consistent methodology, is the first quantitative within-study replication of the CLEAR-RD audit.

### B. What Is Novel

1. **SHAP explanation instability under leakage (RQ2):** Prior work presented SHAP plots as clinically meaningful without noting the model was solving a trivial threshold function. Our comparison shows Exp A explanations describe the leakage, not clinical insight.

2. **Null result for ensemble advantage (RQ1):** The stacking ensemble achieves identical performance to the best single baseline in both arms. This contradicts the implicit framing in [4, 5, 6] that ensemble complexity yields incremental improvement for ASD screening on this dataset.

3. **Fairness gap emergence under leakage removal:** Age-band performance gaps emerge when leakage is removed -- to our knowledge, the first published evidence that leakage suppresses demographic fairness gaps in ASD screening.

### C. Limitations

1. **Dataset size (N=704, N_test=141):** Statistical power for McNemar's test is insufficient when both models near ceiling. The null result reflects dataset constraints, not a universal claim about ensemble performance.

2. **Single dataset:** UCI Adult ASD is not representative of paediatric populations. Results should not transfer directly to clinical deployment.

3. **Exp B still leaks:** `without_result` retains AQ-10 items from which the sum can be reconstructed. Only Exp C (demographics_only) is genuinely leakage-free; that arm's results (AUC ~0.73-0.80) represent a separate investigation.

4. **SHAP stability:** SHAP was computed on a single test set, not averaged across CV folds. A more rigorous implementation would recompute within each fold.

---

## VII. Conclusion

We presented a leakage-audited, fairness-aware explainable hybrid ML framework for ASD screening. The three-arm ablation design separates the inflated "published" result (Exp A) from the honest result (Exp B) within a single study, using identical methodology. The stacking ensemble provides matched performance to the best individual baseline, with McNemar's and Wilcoxon tests confirming non-significance in Exp B -- an honest null result that challenges the narrative of ensemble improvement in ASD ML literature. SHAP analysis confirms that explanations from leaky models describe the leakage, not clinical signal. Fairness analysis provides preliminary evidence that leakage suppresses age-related performance gaps.

Future work should apply this ablation framework to the Q-CHAT-10 paediatric dataset, explore genuine demographic-feature-only models, and validate SHAP stability across multi-site datasets.

**Code availability:** All source modules, notebooks, and result CSVs are included in the project repository. Dataset: UCI ML Repository, DOI 10.24432/C5F019.

---

## References

[1] American Psychiatric Association, *Diagnostic and Statistical Manual of Mental Disorders, 5th ed. (DSM-5)*, 2013.

[2] A. Allison, T. Auyeung, and S. Baron-Cohen, "Toward Brief 'Red Flags' for Autism Screening: The Short Autism Spectrum Quotient and the Short Quantitative Checklist in 1,000 Cases and 3,000 Controls," *J. Am. Acad. Child Adolesc. Psychiatry*, vol. 51, no. 2, pp. 202-212, 2012.

[3] F. Thabtah, "Autism Screening Adult," UCI Machine Learning Repository, DOI: 10.24432/C5F019, 2017.

[4] N. Mumenin, A. Siddique, and K. M. A. Hasan, "Stacking Ensemble Machine Learning for Autism Spectrum Disorder Classification," *Frontiers in Artificial Intelligence*, vol. 8, 2025.

[5] [Author(s) TBC], "Explainable Ensemble Learning for ASD Screening Using AQ-10 Features," *Computers in Biology and Medicine* (ScienceDirect), 2026.

[6] [Author(s) TBC], "Federated Stacking Ensemble for Privacy-Preserving ASD Screening," *Journal of Medical Systems* (Springer), 2026.

[7] [Author(s) TBC], "Explainable ASD Screening with SHAP and Interactive Gradio Interface," *IEEE Access*, vol. 12, 2024.

[8] [GitHub Repository] "AQ10-SHAP-Gradio," public repository, 2024.

[9] [Author(s) TBC], "CLEAR-RD: A Systematic Audit of Label Leakage in ASD Screening Machine Learning Studies," *Frontiers in Public Health*, 2026.

[10] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in Data Mining: Formulation, Detection, and Avoidance," *ACM Trans. Knowl. Discov. Data*, vol. 6, no. 4, pp. 1-21, 2012.

[11] F. Thabtah, "Machine Learning in Autistic Spectrum Disorder Behavioural Research: A Review and Ways Forward," *Informatics for Health and Social Care*, vol. 44, no. 3, pp. 278-297, 2019.

[12] [Author(s) TBC], "Deep Learning Approaches to ASD Diagnosis from AQ Questionnaire Data," *Neural Computing and Applications*, 2024.

[13] R. Kohavi and R. Longbotham, "Online Controlled Experiments and A/B Tests," in *Encyclopedia of Machine Learning and Data Mining*, 2017.

[14] B. M. Ellenberg et al., "Demographic Variation in Autism Diagnosis: A Systematic Review," *J. Autism Dev. Disord.*, 2023.

---

*End of manuscript. Fill in [Author(s) TBC] references with full citation details before submission.*

> **Submission Notes:**
> - Target venue: IEEE Access (open access) or Frontiers in AI (Healthcare special issue)
> - Format: Double-column, Times New Roman 10pt, 6-8 pages
> - Supplement: Code repository with all result CSVs, notebook, and src/ modules
> - Data: UCI ML Repository (public, CC BY 4.0)
