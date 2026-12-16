# Customer Churn Analysis – Telecom Industry (CS307 Final Project)

## Overview
This project delivers an end-to-end, statistically rigorous, leakage-free analytical pipeline and interactive analytics dashboard for **Customer Churn Analysis in the Telecommunications Industry** using the IBM Telco Customer Churn dataset (`N = 7,043` unique customers).

All data wrangling, exploratory visualization, feature engineering, feature selection, algorithmic complexity analysis, probability & hypothesis testing, Principal Component Analysis (PCA), and predictive validation are modularized under `src/`, verified by `pytest` under `tests/`, and executed end-to-end in `notebooks/Customer_Churn_Analysis_Final.ipynb`.

---

## Project Structure

```text
Customer-Churn-Analysis-Telecom-Industry-main/
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Untouched raw dataset (7,043 x 21)
│   ├── processed/
│   │   ├── cleaned_telco_churn.csv                # Validated clean dataset (7,043 x 20)
│   │   ├── engineered_telco_churn.csv             # 9 verified behavioral features
│   │   └── dashboard_telco_churn.csv              # Dashboard dataset w/ 5-fold OOF churn risk
│   └── README.md
├── notebooks/
│   └── Customer_Churn_Analysis_Final.ipynb        # Executed end-to-end in fresh kernel (0 errors)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                           # Data wrangling, quality & consistency checks
│   ├── eda.py                                     # 15-dimension EDA tables & 300-DPI charts
│   ├── feature_engineering.py                     # Repaired + extended features & validation
│   ├── feature_selection.py                       # Corr, Chi2, RFE, L1, CV & Big-O complexity
│   ├── statistical_analysis.py                    # Probabilities, normality, 8 hypothesis tests
│   ├── pca_analysis.py                            # Leakage-free standardized PCA & loadings
│   └── run_pipeline.py                            # Full pipeline orchestrator
├── dashboard/
│   ├── app.py                                     # 3-page interactive Streamlit SaaS dashboard
│   ├── shared_data.py                             # Cached data & 8 synced sidebar filters + Reset
│   ├── app_pages/                                 # Executive Overview, Customer Behavior, Risk Analysis
│   ├── .streamlit/config.toml                     # Midnight Navy / Dark Slate / Electric Violet theme
│   ├── Customer_Churn_Final.pbix                  # Preserved Power BI file
│   ├── powerbi_theme.json                         # SaaS dark theme JSON for Power BI Desktop
│   ├── powerbi_dax_measures.dax                   # 17 verified DAX measures for Pages 1–3
│   ├── PowerBI_Implementation_Guide.md            # Step-by-step Power BI Desktop setup & checklist
│   └── screenshots/                               # Verified dashboard page renders
├── reports/
│   ├── Final_Report.pdf                           # 18-page academic report (Word-exported PDF)
│   ├── Final_Report.docx                          # Editable Word academic report
│   ├── Discussion_Guide.pdf                       # 8-page viva guide (55 Q&As)
│   ├── Discussion_Guide.docx                      # Editable Word discussion guide
│   ├── Flowchart.png                              # High-DPI 10-stage analytical flowchart
│   └── Flowchart_Original.drawio                  # Preserved editable draw.io diagram
├── results/
│   ├── figures/                                   # 12 publication-quality PNG charts
│   ├── tables/                                    # Verified CSV output tables
│   └── evaluation/                                # pipeline_summary.json, complexity & QA matrix
├── tests/                                         # Automated pytest + Streamlit AppTest suite
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Key Verified Results

- **Churn Baseline:** `1,869` churned (`26.54%`) vs. `5,174` retained (`73.46%`) across `7,043` unique customers (`0` missing values after domain imputation `TotalCharges = tenure * MonthlyCharges` for 11 `tenure=0` records; `0` continuous IQR outliers; `1,142` `SeniorCitizen` flags preserved).
- **Engineered Features (9):** `TenureGroup`, `AvgMonthlySpend`, `IsLongContract`, `PaperlessAndElectronic`, `HasTechSupportOrSecurity`, `ServiceCount`, `HasInternet`, `HasAutoPay`, `ChargeGrowthRatio` — all verified non-constant with zero nulls after fixing lowercase comparison bugs.
- **Feature Selection & Validation:** Train-only (`80/20` stratified split) comparison of Pearson Correlation, Chi-Square, RFE, and L1 Logistic Regression yields `17` consensus non-redundant features achieving **Held-out Test ROC-AUC = `0.8423`** (5-Fold CV ROC-AUC = `0.8460 ± 0.0134`).
- **Statistical Hypothesis Suite (`α = 0.05`):** All 8 null hypotheses rejected (`MonthlyCharges` Welch $t = 18.41$, Welch-Satterthwaite $df = 4135.80$, $p = 8.59 \times 10^{-73}$, Cohen's $d = 0.446$; `tenure` Welch $t = -34.82$, $df = 4048.29$, $p = 1.20 \times 10^{-232}$, $d = -0.852$; `Contract` $\chi^2 = 1184.60$, Cramér's $V = 0.410$; `PaymentMethod` $\chi^2 = 648.14$, $V = 0.303$; `Contract vs MonthlyCharges` ANOVA $F = 20.83$, $p = 9.58 \times 10^{-10}$, $\eta^2 = 0.0059$ negligible practical variance).
- **PCA (Leakage-Free):** Collapsing redundant `no internet service` flags yields `23` clean standardized features; `12` components retain `82.36%` of total variance (`PC1 = 23.84%` Spend & Usage Intensity; `PC2 = 13.04%` Commitment vs. E-Check/Fiber Risk).

---

## How to Run the Entire Project

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the end-to-end analytical pipeline (generates processed CSVs, tables, and figures):**
   ```bash
   python -m src.run_pipeline
   ```
3. **Run all automated unit & dashboard tests (7 tests):**
   ```bash
   pytest -v
   ```
4. **Launch the interactive 3-page SaaS Dashboard:**
   ```bash
   streamlit run dashboard/app.py
   ```
5. **Power BI Desktop Integration:** See [dashboard/PowerBI_Implementation_Guide.md](dashboard/PowerBI_Implementation_Guide.md) for importing `powerbi_theme.json`, `powerbi_dax_measures.dax`, and `data/processed/dashboard_telco_churn.csv` into `dashboard/Customer_Churn_Final.pbix`.
