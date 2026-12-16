# Data Directory Documentation

## Structure
- `raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`: Untouched original IBM Telco Customer Churn dataset (7,043 rows × 21 columns). Never modified by scripts.
- `processed/cleaned_telco_churn.csv`: Output of `src/preprocessing.py` (7,043 rows × 20 columns; `customerID` dropped, `TotalCharges` coerced & domain-imputed for 11 `tenure=0` records, categorical text normalized, `SeniorCitizen` preserved as binary categorical, `Churn` mapped to `0/1`, 0 missing values).
- `processed/engineered_telco_churn.csv`: Output of `src/feature_engineering.py` (7,043 rows × 29 columns; 6 repaired + 3 additional leakage-free behavioral features).
- `processed/dashboard_telco_churn.csv`: Enriched dataset powering the Streamlit & Power BI dashboards (adds `Churn_Status`, `SeniorCitizen_Label`, out-of-fold 5-fold CV `Predicted_Churn_Prob`, and `Risk_Tier`).
