"""Principal Component Analysis (PCA) module — strictly leakage-free.

Excludes Churn and any label derivatives, collapses duplicate 'no internet service'
and 'no phone service' OHE columns, splits 80/20 stratified BEFORE fitting
StandardScaler and PCA on X_train ONLY, and validates variance capture,
reconstruction R^2, and churn centroids on held-out X_test projections.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def prepare_pca_matrix(
    df: pd.DataFrame,
    collapse_redundant_no_service: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare leakage-free encoded feature matrix X and target vector y for PCA."""
    work = df.copy()
    for leaky in ["Churn_Label", "churn_label", "Churn_Probability", "Predicted_Churn_Prob"]:
        if leaky in work.columns:
            work = work.drop(columns=[leaky])

    y = work["Churn"].astype(int)
    X_raw = work.drop(columns=["Churn"])

    if "SeniorCitizen" in X_raw.columns:
        X_raw["SeniorCitizen"] = X_raw["SeniorCitizen"].astype(int).astype(str)

    if collapse_redundant_no_service:
        for col in INTERNET_ADDON_COLS:
            if col in X_raw.columns:
                X_raw[col] = X_raw[col].replace("no internet service", "no")
        if "MultipleLines" in X_raw.columns:
            X_raw["MultipleLines"] = X_raw["MultipleLines"].replace("no phone service", "no")

    if "TenureGroup" in X_raw.columns:
        X_raw = X_raw.drop(columns=["TenureGroup"])

    X_encoded = pd.get_dummies(X_raw, drop_first=True, dtype=float)
    assert "Churn" not in X_encoded.columns
    assert not any("Churn" in c for c in X_encoded.columns)
    return X_encoded, y


def run_pca_analysis(df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    """Fit StandardScaler and PCA strictly on X_train; project and validate on held-out X_test."""
    X_clean, y = prepare_pca_matrix(df, collapse_redundant_no_service=True)
    X_raw_ohe, _ = prepare_pca_matrix(df, collapse_redundant_no_service=False)

    # 1. Stratified 80/20 split BEFORE any scaling or PCA fitting (prevents test leakage)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_clean, y, test_size=0.2, random_state=random_state, stratify=y
    )

    # 2. Fit StandardScaler & PCA strictly on X_train
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)

    pca_tr = PCA(random_state=random_state)
    X_tr_pca = pca_tr.fit_transform(X_tr_scaled)
    X_te_pca = pca_tr.transform(X_te_scaled)

    # Uncollapsed baseline on X_tr for transparent comparison
    X_raw_tr, _ = train_test_split(X_raw_ohe, test_size=0.2, random_state=random_state, stratify=y)
    X_raw_tr_scaled = StandardScaler().fit_transform(X_raw_tr)
    pca_uncollapsed = PCA(random_state=random_state).fit(X_raw_tr_scaled)

    ev_ratio = pca_tr.explained_variance_ratio_
    cum_ev = np.cumsum(ev_ratio)
    eigenvalues = pca_tr.explained_variance_

    # Held-out test variance captured per component
    test_total_var = float(np.var(X_te_scaled, axis=0, ddof=1).sum())
    test_comp_vars = np.var(X_te_pca, axis=0, ddof=1)
    test_ev_ratio = test_comp_vars / test_total_var if test_total_var > 0 else np.zeros_like(ev_ratio)
    test_cum_ev = np.cumsum(test_ev_ratio)

    variance_table = pd.DataFrame({
        "PC": [f"PC{i+1}" for i in range(len(ev_ratio))],
        "Eigenvalue": np.round(eigenvalues, 4),
        "Explained_Variance_Ratio": np.round(ev_ratio, 4),
        "Explained_Variance_Pct": np.round(ev_ratio * 100, 2),
        "Cumulative_Variance_Pct": np.round(cum_ev * 100, 2),
        "Test_EV_Pct": np.round(test_ev_ratio * 100, 2),
        "Test_Cumulative_Pct": np.round(test_cum_ev * 100, 2),
    })

    k_kaiser = int((eigenvalues > 1.0).sum())
    k_80 = int(np.argmax(cum_ev >= 0.80) + 1)
    k_90 = int(np.argmax(cum_ev >= 0.90) + 1)
    n_components_selected = k_80

    # Held-out test reconstruction R^2 at selected k
    X_te_recon = (X_te_pca[:, :n_components_selected] @ pca_tr.components_[:n_components_selected])
    ss_res_te = float(np.sum((X_te_scaled - X_te_recon) ** 2))
    ss_tot_te = float(np.sum((X_te_scaled - np.mean(X_te_scaled, axis=0)) ** 2))
    test_reconstruction_r2 = 1.0 - ss_res_te / ss_tot_te if ss_tot_te > 0 else 0.0

    loadings_df = pd.DataFrame(
        pca_tr.components_[:4].T,
        columns=["PC1", "PC2", "PC3", "PC4"],
        index=X_clean.columns,
    )

    top_loadings: dict[str, pd.DataFrame] = {}
    for pc in ["PC1", "PC2", "PC3", "PC4"]:
        sub = loadings_df[[pc]].copy()
        sub["abs_loading"] = sub[pc].abs()
        top_loadings[pc] = sub.sort_values("abs_loading", ascending=False).head(8)

    # Project train & held-out test scores strictly from train-fit PCA
    train_scores = pd.DataFrame(X_tr_pca[:, :4], columns=["PC1", "PC2", "PC3", "PC4"])
    train_scores["Churn"] = y_tr.values
    train_scores["Split"] = "Train"

    test_scores = pd.DataFrame(X_te_pca[:, :4], columns=["PC1", "PC2", "PC3", "PC4"])
    test_scores["Churn"] = y_te.values
    test_scores["Split"] = "Test"

    all_scores = pd.concat([train_scores, test_scores], ignore_index=True)
    churn_centroids_train = train_scores.groupby("Churn")[["PC1", "PC2", "PC3", "PC4"]].mean().round(4)
    churn_centroids_test = test_scores.groupby("Churn")[["PC1", "PC2", "PC3", "PC4"]].mean().round(4)

    return {
        "n_features_clean": int(X_clean.shape[1]),
        "n_features_uncollapsed": int(X_raw_ohe.shape[1]),
        "train_size": int(len(X_tr)),
        "test_size": int(len(X_te)),
        "feature_names": list(X_clean.columns),
        "variance_table": variance_table,
        "uncollapsed_pc1_ev_pct": round(float(pca_uncollapsed.explained_variance_ratio_[0] * 100), 2),
        "k_kaiser": k_kaiser,
        "k_80_pct": k_80,
        "k_90_pct": k_90,
        "selected_n_components": n_components_selected,
        "selected_cum_variance_pct": round(float(cum_ev[n_components_selected - 1] * 100), 2),
        "test_cum_variance_selected_pct": round(float(test_cum_ev[n_components_selected - 1] * 100), 2),
        "test_reconstruction_r2": round(float(test_reconstruction_r2), 4),
        "scores_df": test_scores,
        "all_scores_df": all_scores,
        "loadings_df": loadings_df.round(4),
        "top_loadings": top_loadings,
        "churn_centroids": churn_centroids_test,
        "churn_centroids_train": churn_centroids_train,
    }


if __name__ == "__main__":
    from src.preprocessing import preprocess_telco_data

    clean_df, _ = preprocess_telco_data(output_path=None)
    pca_res = run_pca_analysis(clean_df)
    print("Clean features:", pca_res["n_features_clean"], "vs uncollapsed:", pca_res["n_features_uncollapsed"])
    print("Kaiser (>1):", pca_res["k_kaiser"], "| >=80%:", pca_res["k_80_pct"], "| >=90%:", pca_res["k_90_pct"])
    print("Train cum var:", pca_res["selected_cum_variance_pct"], "| Test cum var:", pca_res["test_cum_variance_selected_pct"], "| Test Recon R2:", pca_res["test_reconstruction_r2"])
    print("\nVariance Table (top 12):\n", pca_res["variance_table"].head(12))
    print("\nHeld-out Test Churn centroids:\n", pca_res["churn_centroids"])
    print("\nTrain Churn centroids:\n", pca_res["churn_centroids_train"])
