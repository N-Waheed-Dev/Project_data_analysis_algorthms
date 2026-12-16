# Power BI Dashboard Upgrade & Verification Guide

## 1. Environment Disclosure & Honest Verification Status
- The original repository includes `Customer Churn.pbix` (`DataModel` in proprietary compressed VertiPaq ABF format + `Report/Layout` JSON).
- **Power BI Desktop (`PBIDesktop.exe`) is NOT installed in this Windows environment** (verified via registry, `Program Files`, and `Get-StartApps`).
- Because `.pbix` `DataModel` binaries cannot be reliably rebuilt or visually rendered headlessly without Power BI Desktop, we **did not blindly corrupt** the binary `DataModel` or falsely claim the `.pbix` was opened in Power BI Desktop.
- Instead, we deliver:
  1. **A live, fully verified, 3-page interactive Streamlit SaaS Analytics Dashboard** (`dashboard/app.py`) implementing 100% of Part 7 requirements, tested via `AppTest` and live HTTP server inspection.
  2. **Complete Power BI Desktop upgrade assets** ready for one-click import into `dashboard/Customer_Churn_Final.pbix`:
     - `data/processed/dashboard_telco_churn.csv` (7,043 rows, engineered features, and validated 5-fold OOF Logistic Regression churn probabilities & risk tiers).
     - `dashboard/powerbi_theme.json` (exact Midnight Navy `#151B2B` / Dark Slate `#202A3B` / Electric Violet `#8B5CF6` / Soft Cyan `#67D5E8` / Emerald `#34D399` / Amber `#FBBF24` / Rose `#FB7185` SaaS theme).
     - `dashboard/powerbi_dax_measures.dax` (all 17 verified DAX measures across Pages 1–3).

---

## 2. Step-by-Step Power BI Desktop Implementation Steps
1. **Open** `dashboard/Customer_Churn_Final.pbix` in **Power BI Desktop** (Windows).
2. **Update Data Source:**
   - Go to **Transform data → Data source settings** (or **Get data → Text/CSV**).
   - Point the table to `data/processed/dashboard_telco_churn.csv` (rename query to `dashboard_telco_churn`), confirm data types (`tenure` Whole Number, `MonthlyCharges`, `TotalCharges`, `Predicted_Churn_Prob` Decimal Number, `Churn` Whole Number), and click **Close & Apply**.
3. **Apply SaaS Dark Theme:**
   - Go to **View → Themes → Browse for themes** and select `dashboard/powerbi_theme.json`.
   - Remove the old Comic Sans title shape and smoke background image.
4. **Create Verified DAX Measures:**
   - In **Model / Report view**, create a `_Measures` table (or add directly to `dashboard_telco_churn`) and paste each measure from `dashboard/powerbi_dax_measures.dax`.
   - Format `Overall Churn Rate`, `Customer Retention Rate`, `Long Contract Share`, `AutoPay Adoption Rate`, `Paperless Electronic Share`, `Average Predicted Churn Probability`, and `High Risk Share` as **Percentage (0.00%)**.
   - Format `Average Monthly Charges`, `Total Monthly Revenue`, `Monthly Revenue at Risk`, and `Retained High Risk Opportunity Revenue` as **Currency ($)**.
5. **Build the 3 Dashboard Pages:**
   - **Page 1: Executive Overview**
     - Top KPI Cards (7): `[Total Customers]` (7,043), `[Churned Customers]` (1,869), `[Retained Customers]` (5,174), `[Overall Churn Rate]` (26.54%), `[Customer Retention Rate]` (73.46%), `[Average Monthly Charges]` ($64.76), `[Average Tenure Months]` (32.37).
     - Visuals: Churn Distribution Donut (`Churn_Status`), Churn Rate by `Contract` Bar Chart, Churn Rate by `PaymentMethod` Bar Chart, Churn Rate by `InternetService` Column Chart, Churn Rate by `TenureGroup` Column Chart, `MonthlyCharges` vs `Churn_Status` Box/Distribution Chart, Churn by `gender`, `SeniorCitizen_Label`, `TechSupport`, and `ServiceCount` distribution.
   - **Page 2: Customer Behavior**
     - Tenure histogram / area profile by `Churn_Status`, MonthlyCharges density / violin comparison, Contract vs InternetService matrix heatmap (`[Overall Churn Rate]`), Payment behavior vs `HasAutoPay`, `ServiceCount` adoption curve, High-risk behavioral segment table (`Contract = month-to-month` + `PaymentMethod = electronic check` + `TenureGroup = 0-12`).
   - **Page 3: Churn Risk Analysis**
     - KPIs: `[Average Predicted Churn Probability]` (26.54%), `[High or Critical Risk Customers]` (1,622), `[Retained High Risk Opportunity Revenue]`.
     - Visuals: `Risk_Tier` distribution bar/donut chart (explicitly labeled **"5-Fold Cross-Validated Logistic Regression (ROC-AUC = 0.8423)"**), Key Churn Drivers ranked by L1 standardized log-odds, Retained High-Risk Customer Watchlist table sorted by `Predicted_Churn_Prob` descending, and Actionable Retention Recommendations card.
6. **Configure Interactive Slicers & Reset Button:**
   - Add 8 synced slicers across pages (View → Sync slicers): `Contract`, `InternetService`, `PaymentMethod`, `gender`, `tenure` (Between slider), `MonthlyCharges` (Between slider), `SeniorCitizen_Label`, `Churn_Status`.
   - Add a **Reset Filters** bookmark (`View → Bookmarks → Add` with all slicers cleared, bound to a pill button's Action = Bookmark).

---

## 3. Manual Verification Checklist (Run inside Power BI Desktop)
1. [ ] `.pbix` opens with zero model errors.
2. [ ] All 3 pages render cleanly with midnight navy `#151B2B` canvas and dark slate `#202A3B` cards.
3. [ ] Every visual loads with zero broken fields or missing relationships.
4. [ ] All 8 slicers cross-filter every relevant visual on all 3 pages.
5. [ ] `[Total Customers]` = `7,043`, `[Churned Customers]` = `1,869`, `[Overall Churn Rate]` = `26.54%`.
6. [ ] Reset Filters bookmark restores all 8 slicers to unfiltered defaults.
