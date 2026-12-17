# Customer Churn Analysis — Automated Execution Report

- **Environment:** Local Jupyter
- **Project Root:** `D:\nadahager_Customer-Churn-Analysis-Telecom-Industry-main\Customer-Churn-Analysis-Telecom-Industry-main`
- **Cleaned Dataset:** `7043 x 20` (Nulls: `0`)
- **Consensus Model & VIF:** `Consensus Logistic Regression (12 Features)` (Max VIF: `3.003`, Condition Number: `4.62`)
- **Nested 5-Fold OOF ROC-AUC:** `0.8415` (Brier: `0.1371`)
- **CV-Selected Final ML Model:** `GradientBoosting_Tuned` (Train CV5 AUC: `0.8491`; Held-Out Test AUC: `0.8441`)
- **PCA 80% Threshold:** `k = 12` (Train `82.47%`, Test `81.87%`, Recon R^2 `0.8186`)
- **Saved Figures:** `16` PNGs in `results/figures/`
- **Saved Tables:** `17` CSVs in `results/tables/`