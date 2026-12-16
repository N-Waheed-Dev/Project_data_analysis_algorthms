"""Unit tests for feature engineering fixes and validation."""

from src.feature_engineering import (
    ENGINEERED_FEATURE_NAMES,
    engineer_features,
    validate_engineered_features,
)
from src.preprocessing import preprocess_telco_data


def test_engineered_features_non_degenerate_and_accurate():
    clean_df, _ = preprocess_telco_data(output_path=None)
    fe_df = engineer_features(clean_df)
    validation = validate_engineered_features(fe_df)

    for feat in ENGINEERED_FEATURE_NAMES:
        assert feat in fe_df.columns
        assert validation[feat]["null_count"] == 0
        assert validation[feat]["is_constant"] is False

    # Verify previously broken features now match exact domain counts
    expected_long_contract = int(clean_df["Contract"].isin(["one year", "two year"]).sum())
    assert int(fe_df["IsLongContract"].sum()) == expected_long_contract
    assert expected_long_contract > 0

    expected_pe = int(
        ((clean_df["PaperlessBilling"] == "yes") & (clean_df["PaymentMethod"] == "electronic check")).sum()
    )
    assert int(fe_df["PaperlessAndElectronic"].sum()) == expected_pe
    assert expected_pe > 0

    expected_ts = int(
        ((clean_df["TechSupport"] == "yes") | (clean_df["OnlineSecurity"] == "yes")).sum()
    )
    assert int(fe_df["HasTechSupportOrSecurity"].sum()) == expected_ts
    assert expected_ts > 0

    assert fe_df["ServiceCount"].min() == 0
    assert fe_df["ServiceCount"].max() == 6
    assert fe_df["ServiceCount"].mean() > 1.0
