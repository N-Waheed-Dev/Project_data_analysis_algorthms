"""Unit tests for data wrangling and preprocessing."""

from src.preprocessing import preprocess_telco_data


def test_preprocessing_shape_nulls_and_senior_citizen():
    df, report = preprocess_telco_data(output_path=None)
    assert df.shape == (7043, 20)
    assert df.isnull().sum().sum() == 0
    assert report["missing_value_treatment"]["coerced_total_charges_nulls"] == 11
    assert report["missing_value_treatment"]["all_coerced_nulls_have_zero_tenure"] is True
    # SeniorCitizen must NOT be wiped to all 0s!
    assert df["SeniorCitizen"].nunique() == 2
    assert (df["SeniorCitizen"] == "1").sum() == 1142
    assert (df["SeniorCitizen"] == "0").sum() == 5901
    # Churn binary counts
    assert df["Churn"].sum() == 1869
    assert (df["Churn"] == 0).sum() == 5174
    # Zero continuous outliers
    assert report["outlier_analysis"]["total_iqr_outliers_found"] == 0
    assert report["consistency_checks"]["all_checks_passed"] is True
