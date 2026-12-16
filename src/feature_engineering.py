"""Feature engineering and individual feature validation module.

Fixes the case-sensitivity bugs present in the original notebook (where
lowercase categorical values were compared against Title-Case literals) and
adds validated, leakage-free customer behavior features.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENGINEERED_PATH = PROJECT_ROOT / "data" / "processed" / "engineered_telco_churn.csv"

ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ENGINEERED_FEATURE_NAMES = [
    "TenureGroup",
    "AvgMonthlySpend",
    "IsLongContract",
    "PaperlessAndElectronic",
    "HasTechSupportOrSecurity",
    "ServiceCount",
    "HasInternet",
    "HasAutoPay",
    "ChargeGrowthRatio",
]


def engineer_features(
    df: pd.DataFrame,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Create domain-driven features using case-insensitive normalized comparisons.

    Note: Never reads or derives features from the target column ``Churn``,
    ensuring zero target leakage.
    """
    df_fe = df.copy()

    # Drop any accidental visualization helper labels if passed from EDA
    for leaky_col in ["Churn_Label", "churn_label"]:
        if leaky_col in df_fe.columns:
            df_fe = df_fe.drop(columns=[leaky_col])

    # Normalize SeniorCitizen type consistently to string '0'/'1'
    if "SeniorCitizen" in df_fe.columns:
        df_fe["SeniorCitizen"] = df_fe["SeniorCitizen"].astype(int).astype(str)

    # 1. TenureGroup: customer lifecycle segmentation
    df_fe["TenureGroup"] = pd.cut(
        df_fe["tenure"],
        bins=[-1, 12, 24, 48, 1000],
        labels=["0-12", "13-24", "25-48", "49+"],
    ).astype(str)

    # 2. AvgMonthlySpend: historical realized monthly spend (safe against tenure == 0)
    tenure_safe = df_fe["tenure"].replace(0, 1)
    df_fe["AvgMonthlySpend"] = (df_fe["TotalCharges"] / tenure_safe).astype(float)

    # 3. IsLongContract: 1 if 1-year or 2-year contract (case-insensitive fix)
    contract_norm = df_fe["Contract"].astype(str).str.strip().str.lower()
    df_fe["IsLongContract"] = contract_norm.isin(["one year", "two year"]).astype(int)

    # 4. PaperlessAndElectronic: digital-only high-risk billing indicator (case-insensitive fix)
    paperless_norm = df_fe["PaperlessBilling"].astype(str).str.strip().str.lower()
    payment_norm = df_fe["PaymentMethod"].astype(str).str.strip().str.lower()
    df_fe["PaperlessAndElectronic"] = (
        (paperless_norm == "yes") & payment_norm.str.contains("electronic", na=False)
    ).astype(int)

    # 5. HasTechSupportOrSecurity: protection/support dependency flag (case-insensitive fix)
    tech_norm = df_fe["TechSupport"].astype(str).str.strip().str.lower()
    sec_norm = df_fe["OnlineSecurity"].astype(str).str.strip().str.lower()
    df_fe["HasTechSupportOrSecurity"] = (
        (tech_norm == "yes") | (sec_norm == "yes")
    ).astype(int)

    # 6. ServiceCount: number of active optional add-on services (0..6) (case-insensitive fix)
    addon_matrix = pd.DataFrame(
        {
            col: (df_fe[col].astype(str).str.strip().str.lower() == "yes").astype(int)
            for col in ADDON_COLUMNS
            if col in df_fe.columns
        },
        index=df_fe.index,
    )
    df_fe["ServiceCount"] = addon_matrix.sum(axis=1).astype(int)

    # 7. Additional justified features
    internet_norm = df_fe["InternetService"].astype(str).str.strip().str.lower()
    df_fe["HasInternet"] = (internet_norm != "no").astype(int)
    df_fe["HasAutoPay"] = payment_norm.str.contains("automatic", na=False).astype(int)

    # 8. ChargeGrowthRatio: current MonthlyCharges vs historical AvgMonthlySpend
    # When tenure == 0 (AvgMonthlySpend == 0), set ratio = 1.0 (no historical drift).
    ratio = np.where(
        df_fe["AvgMonthlySpend"] > 0,
        df_fe["MonthlyCharges"] / df_fe["AvgMonthlySpend"],
        1.0,
    )
    df_fe["ChargeGrowthRatio"] = np.round(ratio, 4).astype(float)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df_fe.to_csv(out, index=False)

    return df_fe


def validate_engineered_features(df_fe: pd.DataFrame) -> dict[str, Any]:
    """Validate every engineered feature for non-degeneracy, missing values, and churn signal."""
    report: dict[str, Any] = {}
    has_target = "Churn" in df_fe.columns

    for feat in ENGINEERED_FEATURE_NAMES:
        if feat not in df_fe.columns:
            raise KeyError(f"Missing expected engineered feature: {feat}")

        col = df_fe[feat]
        null_count = int(col.isnull().sum())
        n_unique = int(col.nunique())
        is_constant = n_unique <= 1

        entry: dict[str, Any] = {
            "dtype": str(col.dtype),
            "null_count": null_count,
            "n_unique": n_unique,
            "is_constant": is_constant,
        }

        if pd.api.types.is_numeric_dtype(col):
            entry.update({
                "min": round(float(col.min()), 4),
                "max": round(float(col.max()), 4),
                "mean": round(float(col.mean()), 4),
                "std": round(float(col.std(ddof=1)), 4),
                "nonzero_count": int((col != 0).sum()),
            })
            if has_target and not is_constant:
                entry["corr_with_churn"] = round(float(col.corr(df_fe["Churn"])), 4)
        else:
            entry["value_counts"] = {str(k): int(v) for k, v in col.value_counts().items()}

        if has_target and n_unique <= 10:
            churn_by_val = df_fe.groupby(feat)["Churn"].agg(["count", "mean"])
            entry["churn_rate_by_value"] = {
                str(idx): {
                    "count": int(row["count"]),
                    "churn_rate_pct": round(float(row["mean"] * 100), 2),
                }
                for idx, row in churn_by_val.iterrows()
            }

        if null_count > 0 or is_constant:
            raise AssertionError(f"Engineered feature {feat} failed validation: {entry}")

        report[feat] = entry

    return report


if __name__ == "__main__":
    from src.preprocessing import preprocess_telco_data

    clean_df, _ = preprocess_telco_data(output_path=None)
    fe_df = engineer_features(clean_df, output_path=DEFAULT_ENGINEERED_PATH)
    validation = validate_engineered_features(fe_df)
    for fname, info in validation.items():
        print(f"{fname}: unique={info['n_unique']}, info={info}")
