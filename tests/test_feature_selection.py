"""Unit tests for leakage-free feature selection, VIF pruning, and nested CV/OOF."""

from src.feature_engineering import engineer_features
from src.feature_selection import run_feature_selection_pipeline
from src.preprocessing import preprocess_telco_data


def test_feature_selection_no_leakage_vif_and_valid_auc():
    clean_df, _ = preprocess_telco_data(output_path=None)
    fe_df = engineer_features(clean_df)
    # Deliberately inject target-derived columns to prove pipeline strips them
    fe_df["Churn_Label"] = fe_df["Churn"].map({0: "Retained", 1: "Churned"})
    fe_df["Predicted_Churn_Prob"] = fe_df["Churn"].astype(float)

    res = run_feature_selection_pipeline(fe_df)
    all_feats = res["feature_names_encoded"]
    assert not any("Churn" in f for f in all_feats)
    assert not any("Churn" in f for f in res["final_selected_features"])
    assert len(res["final_selected_features"]) >= 10

    # Multicollinearity resolved: AvgMonthlySpend dropped, max VIF <= 10.0, well-conditioned
    assert not ("MonthlyCharges" in res["final_selected_features"] and "AvgMonthlySpend" in res["final_selected_features"])
    assert res["model_validation"]["max_vif_after_pruning"] <= 10.0
    assert res["model_validation"]["condition_number_after_pruning"] < 20.0

    # Validated ROC-AUC (test, nested CV, nested OOF) should be realistic (~0.83-0.86, NOT 1.0)
    auc_test = res["model_validation"]["consensus_model"]["roc_auc"]
    auc_cv = res["model_validation"]["consensus_model"]["cv5_roc_auc_mean"]
    auc_oof = res["model_validation"]["oof_nested_5fold"]["roc_auc"]
    assert 0.78 <= auc_test <= 0.90
    assert 0.78 <= auc_cv <= 0.90
    assert 0.78 <= auc_oof <= 0.90
    assert len(res["oof_churn_probabilities"]) == len(clean_df)
