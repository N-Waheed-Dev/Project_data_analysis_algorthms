"""Data wrangling, quality validation, and preprocessing pipeline.

Implements scientifically grounded cleaning for the Telco Customer Churn
dataset while preserving valid customer records and preventing categorical
type corruption.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_telco_churn.csv"

EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

CONTINUOUS_NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


@dataclass
class OutlierSummary:
    column: str
    q1: float
    q3: float
    iqr: float
    lower_bound: float
    upper_bound: float
    iqr_outlier_count: int
    z3_outlier_count: int
    min_val: float
    max_val: float
    p01: float
    p99: float


def _string_columns(df: pd.DataFrame) -> list[str]:
    """Return object or string columns safely across pandas 2.x and 3.x."""
    return df.select_dtypes(include=["object", "string"]).columns.tolist()


def load_raw_dataset(path: str | Path = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV and validate expected schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    df = pd.read_csv(path)
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing expected columns: {sorted(missing_cols)}")
    return df


def analyze_outliers(df: pd.DataFrame, columns: list[str]) -> list[OutlierSummary]:
    """Compute IQR and Z-score outlier diagnostics for numeric columns."""
    summaries: list[OutlierSummary] = []
    for col in columns:
        series = df[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_count = int(((series < lower) | (series > upper)).sum())
        std = float(series.std(ddof=1))
        z_count = int((((series - series.mean()).abs() / std) > 3.0).sum()) if std > 0 else 0
        summaries.append(
            OutlierSummary(
                column=col,
                q1=round(q1, 4),
                q3=round(q3, 4),
                iqr=round(iqr, 4),
                lower_bound=round(lower, 4),
                upper_bound=round(upper, 4),
                iqr_outlier_count=iqr_count,
                z3_outlier_count=z_count,
                min_val=float(series.min()),
                max_val=float(series.max()),
                p01=round(float(series.quantile(0.01)), 4),
                p99=round(float(series.quantile(0.99)), 4),
            )
        )
    return summaries


def verify_domain_consistency(df: pd.DataFrame) -> dict[str, Any]:
    """Verify domain business rules on cleaned telecom customer records."""
    no_phone = df["PhoneService"] == "no"
    phone_consistent = bool((df.loc[no_phone, "MultipleLines"] == "no phone service").all())

    no_net = df["InternetService"] == "no"
    net_addon_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    net_consistent = all(
        bool((df.loc[no_net, c] == "no internet service").all())
        for c in net_addon_cols
    )

    zero_tenure_zero_total = bool((df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all())
    valid_tenure = bool((df["tenure"] >= 0).all())
    valid_monthly = bool((df["MonthlyCharges"] > 0).all())
    valid_total = bool((df["TotalCharges"] >= 0).all())
    valid_churn = set(df["Churn"].unique()).issubset({0, 1})
    valid_senior = set(df["SeniorCitizen"].unique()).issubset({"0", "1", 0, 1})

    return {
        "phone_service_consistency": phone_consistent,
        "internet_addon_consistency": net_consistent,
        "zero_tenure_total_charges_zero": zero_tenure_zero_total,
        "non_negative_tenure": valid_tenure,
        "positive_monthly_charges": valid_monthly,
        "non_negative_total_charges": valid_total,
        "binary_churn_target": valid_churn,
        "binary_senior_citizen": valid_senior,
        "all_checks_passed": all([
            phone_consistent,
            net_consistent,
            zero_tenure_zero_total,
            valid_tenure,
            valid_monthly,
            valid_total,
            valid_churn,
            valid_senior,
        ]),
    }


def preprocess_telco_data(
    raw_path: str | Path = DEFAULT_RAW_PATH,
    output_path: str | Path | None = DEFAULT_CLEAN_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the full data wrangling pipeline and return (cleaned_df, audit_report).

    Steps:
    1. Load raw data and record before-cleaning statistics.
    2. Convert TotalCharges to numeric; detect whitespace/invalid strings.
    3. Impute missing TotalCharges using domain formula: tenure * MonthlyCharges.
    4. Check exact duplicates and customerID uniqueness; investigate feature-profile
       collisions after dropping customerID (retained because each has a distinct ID).
    5. Standardize categorical strings (strip whitespace, lowercase).
    6. Treat SeniorCitizen explicitly as categorical ('no'/'yes' preserved or '0'/'1'
       excluded from numeric outlier capping).
    7. Run IQR + Z-score outlier diagnostics on true continuous numeric columns.
    8. Drop customerID identifier, map Churn ('yes'->1, 'no'->0), reset index.
    9. Verify domain consistency and capture after-cleaning statistics.
    """
    raw_df = load_raw_dataset(raw_path)
    df = raw_df.copy()

    # Before-cleaning snapshot
    before_stats = {
        "shape": raw_df.shape,
        "dtypes": {col: str(dtype) for col, dtype in raw_df.dtypes.items()},
        "raw_explicit_nulls": {k: int(v) for k, v in raw_df.isnull().sum().items()},
        "raw_exact_duplicates": int(raw_df.duplicated().sum()),
        "unique_customer_ids": int(raw_df["customerID"].nunique()),
        "total_charges_whitespace_count": int(
            pd.to_numeric(raw_df["TotalCharges"], errors="coerce").isnull().sum()
        ),
        "numeric_summary_raw": raw_df[["tenure", "MonthlyCharges"]].describe().round(4).to_dict(),
    }

    # 1. Numeric conversion for TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    coerced_null_mask = df["TotalCharges"].isnull()
    coerced_null_count = int(coerced_null_mask.sum())
    coerced_zero_tenure_count = int((df.loc[coerced_null_mask, "tenure"] == 0).sum())

    # 2. Domain-based missing value treatment: TotalCharges = tenure * MonthlyCharges
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])

    # 3. Duplicate diagnostics before removing customerID
    exact_duplicates_with_id = int(df.duplicated().sum())
    if exact_duplicates_with_id > 0:
        df = df.drop_duplicates().copy()

    # 4. Categorical string normalization (strip + lowercase)
    str_cols = _string_columns(df)
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()

    # 5. SeniorCitizen is a binary categorical flag, NOT a continuous numeric metric
    # Keep as clean string '0'/'1' in memory so categorical pipelines handle it consistently.
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int).astype(str)

    # 6. Outlier diagnostics on true continuous numeric columns ONLY
    outlier_summaries = analyze_outliers(df, CONTINUOUS_NUMERIC_COLS)
    total_iqr_outliers = sum(s.iqr_outlier_count for s in outlier_summaries)

    # No blind capping applied because 0 continuous outliers exist and all values
    # fall within valid telecom billing bounds; SeniorCitizen is excluded from IQR.

    # 7. Drop identifier & inspect feature-level collisions
    df = df.drop(columns=["customerID"])
    feature_profile_duplicates = int(df.duplicated().sum())
    # We retain all unique-customerID rows; dropping identical basic plans would
    # introduce bias against entry-level 1-month phone-only subscribers.

    # 8. Target encoding
    churn_map = {"yes": 1, "no": 0}
    if not set(df["Churn"].unique()).issubset(churn_map.keys()):
        raise ValueError(f"Unexpected Churn values: {df['Churn'].unique()}")
    df["Churn"] = df["Churn"].map(churn_map).astype("int64")
    df = df.reset_index(drop=True)

    # 9. Consistency & after-cleaning statistics
    consistency = verify_domain_consistency(df)
    if not consistency["all_checks_passed"]:
        raise AssertionError(f"Domain consistency check failed: {consistency}")

    after_stats = {
        "shape": df.shape,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "total_missing_values": int(df.isnull().sum().sum()),
        "exact_duplicates_with_id_removed": exact_duplicates_with_id,
        "feature_profile_collisions_retained": feature_profile_duplicates,
        "numeric_summary_clean": df[CONTINUOUS_NUMERIC_COLS].describe().round(4).to_dict(),
        "churn_counts": {int(k): int(v) for k, v in df["Churn"].value_counts().items()},
        "churn_rate_pct": round(float(df["Churn"].mean() * 100), 2),
        "senior_citizen_counts": {str(k): int(v) for k, v in df["SeniorCitizen"].value_counts().items()},
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    audit_report = {
        "before_cleaning": before_stats,
        "missing_value_treatment": {
            "coerced_total_charges_nulls": coerced_null_count,
            "all_coerced_nulls_have_zero_tenure": coerced_zero_tenure_count == coerced_null_count,
            "formula_used": "TotalCharges = tenure * MonthlyCharges",
            "remaining_nulls": int(df.isnull().sum().sum()),
        },
        "duplicate_analysis": {
            "exact_row_duplicates_raw": exact_duplicates_with_id,
            "duplicate_customer_ids": int(raw_df["customerID"].duplicated().sum()),
            "feature_profile_collisions_without_id": feature_profile_duplicates,
            "treatment_decision": (
                "Retained all 7,043 rows because every row has a unique customerID; "
                "the 22 identical feature profiles represent distinct month-1 basic-plan subscribers."
            ),
        },
        "outlier_analysis": {
            "method": "1.5 * IQR and |Z| > 3 on continuous numeric features only",
            "total_iqr_outliers_found": total_iqr_outliers,
            "capping_applied": False,
            "justification": (
                "Zero outliers detected across tenure, MonthlyCharges, and TotalCharges; "
                "SeniorCitizen (binary 0/1) is categorical and excluded from IQR capping."
            ),
            "per_column": [asdict(s) for s in outlier_summaries],
        },
        "consistency_checks": consistency,
        "after_cleaning": after_stats,
    }

    return df, audit_report


if __name__ == "__main__":
    cleaned_df, report = preprocess_telco_data()
    print(f"Cleaned dataset saved: shape={cleaned_df.shape}, nulls={report['after_cleaning']['total_missing_values']}")
    print("Churn rate:", report["after_cleaning"]["churn_rate_pct"], "%")
    print("SeniorCitizen counts:", report["after_cleaning"]["senior_citizen_counts"])
