"""Unit tests for leakage-free train/test split PCA analysis."""

from src.pca_analysis import run_pca_analysis
from src.preprocessing import preprocess_telco_data


def test_pca_no_leakage_train_test_split_and_variance():
    clean_df, _ = preprocess_telco_data(output_path=None)
    clean_df["Churn_Label"] = clean_df["Churn"].map({0: "Retained", 1: "Churned"})
    res = run_pca_analysis(clean_df)

    assert not any("Churn" in f for f in res["feature_names"])
    assert res["n_features_clean"] < res["n_features_uncollapsed"]
    assert res["train_size"] == 5634
    assert res["test_size"] == 1409
    total_ev = res["variance_table"]["Explained_Variance_Ratio"].sum()
    assert abs(total_ev - 1.0) < 1e-3
    assert res["selected_cum_variance_pct"] >= 80.0
    assert res["test_cum_variance_selected_pct"] >= 80.0
    assert res["test_reconstruction_r2"] >= 0.80
