"""End-to-end pipeline orchestrator exporting all processed datasets, tables, and figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.eda import generate_eda_figures
from src.feature_engineering import engineer_features, validate_engineered_features
from src.feature_selection import run_feature_selection_pipeline
from src.pca_analysis import run_pca_analysis
from src.preprocessing import PROJECT_ROOT, preprocess_telco_data
from src.statistical_analysis import run_hypothesis_tests, run_probability_analysis


def _save_feature_selection_figures(fs_res: dict[str, Any], fig_dir: Path) -> list[str]:
    paths: list[str] = []

    # 1. Top features by Chi2 & L1 magnitude
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    top_chi = fs_res["chi2_table"].head(12).iloc[::-1]
    axes[0].barh(top_chi["feature"], top_chi["chi2_score"], color="#8B5CF6", edgecolor="#1E293B")
    axes[0].set_title("Top 12 Features by Chi-Square Score (Train Only)", fontweight="bold")
    axes[0].set_xlabel("Chi-Square Statistic")

    top_l1 = fs_res["l1_table"].head(12).iloc[::-1]
    l1_colors = ["#FB7185" if c > 0 else "#34D399" for c in top_l1["coef"]]
    axes[1].barh(top_l1["feature"], top_l1["coef"], color=l1_colors, edgecolor="#1E293B")
    axes[1].axvline(0, color="#334155", linewidth=1)
    axes[1].set_title("Top 12 L1 Logistic Regression Coefficients (Train Only)", fontweight="bold")
    axes[1].set_xlabel("Standardized Log-Odds Coefficient (+ increases churn)")

    fig.suptitle("Feature Selection Comparison: Filter (Chi2) vs. Embedded (L1)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p1 = fig_dir / "fs_01_chi2_vs_l1.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p1))

    # 2. Consensus Vote Matrix
    cons = fs_res["consensus_table"].head(18).copy()
    mat = cons[["correlation", "chi2", "rfe", "l1"]].astype(int)
    mat.index = cons["feature"]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(mat, annot=True, cmap="Purples", cbar=False, linewidths=0.6, ax=ax)
    ax.set_title("Feature Selection Consensus Matrix (Top 18 Encoded Features)", fontweight="bold", pad=12)
    ax.set_xlabel("Selection Method")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    p2 = fig_dir / "fs_02_consensus_matrix.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p2))

    return paths


def _save_stats_figures(df: pd.DataFrame, prob_res: dict[str, Any], fig_dir: Path) -> list[str]:
    paths: list[str] = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Normal fit overlay vs Empirical MonthlyCharges
    mc = df["MonthlyCharges"].astype(float)
    mu, sigma = prob_res["normality_tests"]["MonthlyCharges"]["mean"], prob_res["normality_tests"]["MonthlyCharges"]["std"]
    sns.histplot(mc, bins=35, stat="density", color="#67D5E8", alpha=0.55, label="Empirical Density", ax=axes[0])
    xs = np.linspace(mc.min(), mc.max(), 300)
    axes[0].plot(xs, stats.norm.pdf(xs, mu, sigma), color="#FB7185", linewidth=2.5, label=f"Normal Fit N({mu:.1f}, {sigma:.1f}^2)")
    axes[0].axvline(80, color="#151B2B", linestyle="--", label="Threshold ($80)")
    axes[0].set_title("MonthlyCharges: Empirical vs. Normal Distribution Fit", fontweight="bold")
    axes[0].set_xlabel("Monthly Charges ($)")
    axes[0].legend()

    # Conditional Probabilities P(Churn | Segment)
    ind = prob_res["independence_checks"].copy()
    axes[1].barh(ind["event_A"], ind["P(Churn | A)"] * 100, color="#8B5CF6", edgecolor="#1E293B")
    axes[1].axvline(prob_res["descriptive_probabilities"]["P(Churn)"] * 100, color="#FB7185", linestyle="--", linewidth=2, label="Baseline P(Churn) = 26.5%")
    axes[1].set_title("Conditional Churn Probability P(Churn | Segment)", fontweight="bold")
    axes[1].set_xlabel("Conditional Probability (%)")
    axes[1].set_xlim(0, 58)
    for i, v in enumerate(ind["P(Churn | A)"] * 100):
        axes[1].text(v + 0.8, i, f"{v:.1f}%", va="center", fontweight="bold")
    axes[1].legend()

    fig.suptitle("Probability Distribution & Conditional Risk Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p1 = fig_dir / "stats_01_probability_distributions.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p1))
    return paths


def _save_pca_figures(pca_res: dict[str, Any], fig_dir: Path) -> list[str]:
    paths: list[str] = []
    vt = pca_res["variance_table"]

    # 1. Scree + Cumulative Explained Variance
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x_idx = np.arange(1, len(vt) + 1)
    axes[0].bar(x_idx, vt["Explained_Variance_Pct"], color="#8B5CF6", alpha=0.85, edgecolor="#1E293B")
    axes[0].set_title("Scree Plot: Individual Variance Explained (%)", fontweight="bold")
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Variance Explained (%)")
    axes[0].set_xticks(x_idx[::2])

    axes[1].plot(x_idx, vt["Cumulative_Variance_Pct"], marker="o", color="#151B2B", linewidth=2.2)
    axes[1].axhline(80, color="#FB7185", linestyle="--", label="80% Threshold")
    axes[1].axhline(90, color="#FBBF24", linestyle="--", label="90% Threshold")
    axes[1].axvline(pca_res["k_80_pct"], color="#34D399", linestyle=":", linewidth=2, label=f"Selected k={pca_res['k_80_pct']} ({pca_res['selected_cum_variance_pct']:.1f}%)")
    axes[1].set_title("Cumulative Explained Variance (%)", fontweight="bold")
    axes[1].set_xlabel("Number of Components")
    axes[1].set_ylabel("Cumulative Variance (%)")
    axes[1].legend()

    fig.suptitle("PCA Variance Decomposition & Component Selection", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p1 = fig_dir / "pca_01_explained_variance.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p1))

    # 2. 2D and 3D Projections
    scores = pca_res["scores_df"].copy()
    scores["Status"] = scores["Churn"].map({0: "Retained", 1: "Churned"})
    sample_sc = scores.sample(n=min(3000, len(scores)), random_state=42)

    fig = plt.figure(figsize=(15, 6))
    ax1 = fig.add_subplot(1, 2, 1)
    sns.scatterplot(
        data=sample_sc,
        x="PC1",
        y="PC2",
        hue="Status",
        palette={"Retained": "#34D399", "Churned": "#FB7185"},
        alpha=0.55,
        s=25,
        ax=ax1,
    )
    ax1.set_title("2D PCA Projection (PC1 vs PC2)", fontweight="bold")
    ax1.set_xlabel(f"PC1 ({vt.loc[0, 'Explained_Variance_Pct']:.1f}% var)")
    ax1.set_ylabel(f"PC2 ({vt.loc[1, 'Explained_Variance_Pct']:.1f}% var)")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    for status, col in [("Retained", "#34D399"), ("Churned", "#FB7185")]:
        sub = sample_sc[sample_sc["Status"] == status]
        ax2.scatter(sub["PC1"], sub["PC2"], sub["PC3"], c=col, label=status, alpha=0.45, s=14)
    ax2.set_title("3D PCA Projection (PC1, PC2, PC3)", fontweight="bold")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_zlabel("PC3")
    ax2.legend()

    plt.suptitle("Customer Clusters in Principal Component Space (Leakage-Free)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    p2 = fig_dir / "pca_02_2d_3d_projections.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p2))

    # 3. Loadings Heatmap (Top 12 contributing features across PC1..PC4)
    loadings = pca_res["loadings_df"]
    top_feats = loadings.abs().max(axis=1).sort_values(ascending=False).head(14).index
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(loadings.loc[top_feats], annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Top Feature Loadings Across First 4 Principal Components", fontweight="bold", pad=12)
    plt.tight_layout()
    p3 = fig_dir / "pca_03_loadings_heatmap.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p3))

    return paths


def run_all() -> dict[str, Any]:
    """Execute complete analytical pipeline and persist all verified outputs."""
    tab_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    eval_dir = PROJECT_ROOT / "results" / "evaluation"
    proc_dir = PROJECT_ROOT / "data" / "processed"
    for d in [tab_dir, fig_dir, eval_dir, proc_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Data Wrangling
    clean_df, wrangling_report = preprocess_telco_data()

    # 2. Feature Engineering
    fe_df = engineer_features(clean_df, output_path=proc_dir / "engineered_telco_churn.csv")
    fe_validation = validate_engineered_features(fe_df)

    # 3. EDA
    eda_out = generate_eda_figures(fe_df, fig_dir=fig_dir, tab_dir=tab_dir)

    # 4. Feature Selection & Predictive Validation
    fs_res = run_feature_selection_pipeline(fe_df)
    fs_res["correlation_table"].to_csv(tab_dir / "fs_correlation_with_churn.csv", index=False)
    fs_res["chi2_table"].to_csv(tab_dir / "fs_chi2_scores.csv", index=False)
    fs_res["rfe_table"].to_csv(tab_dir / "fs_rfe_rankings.csv", index=False)
    fs_res["l1_table"].to_csv(tab_dir / "fs_l1_coefficients.csv", index=False)
    fs_res["consensus_table"].to_csv(tab_dir / "fs_consensus_matrix.csv", index=False)
    fs_res["vif_table"].to_csv(tab_dir / "fs_vif_table.csv", index=False)
    fs_res["complexity_analysis"].to_csv(eval_dir / "complexity_analysis.csv", index=False)
    fs_figs = _save_feature_selection_figures(fs_res, fig_dir)

    # 5. Probability & Hypothesis Testing
    prob_res = run_probability_analysis(clean_df)
    hyp_res = run_hypothesis_tests(clean_df)
    prob_res["independence_checks"].to_csv(tab_dir / "stats_independence_checks.csv", index=False)
    hyp_res["summary_table"].to_csv(tab_dir / "stats_hypothesis_summary.csv", index=False)
    stats_figs = _save_stats_figures(clean_df, prob_res, fig_dir)

    # 6. PCA
    pca_res = run_pca_analysis(clean_df)
    pca_res["variance_table"].to_csv(tab_dir / "pca_variance_table.csv", index=False)
    pca_res["loadings_df"].to_csv(tab_dir / "pca_loadings.csv")
    pca_res["churn_centroids"].to_csv(tab_dir / "pca_churn_centroids.csv")
    pca_figs = _save_pca_figures(pca_res, fig_dir)

    # 7. Dashboard Enriched Dataset (using strictly nested 5-fold OOF validated Logistic Regression probabilities)
    dash_df = fe_df.copy()
    dash_df["Churn_Status"] = dash_df["Churn"].map({0: "Retained", 1: "Churned"})
    dash_df["SeniorCitizen_Label"] = dash_df["SeniorCitizen"].astype(str).map({"0": "No", "1": "Yes"})
    dash_df["Predicted_Churn_Prob"] = np.round(fs_res["oof_churn_probabilities"], 4)
    dash_df["Risk_Tier"] = pd.cut(
        dash_df["Predicted_Churn_Prob"],
        bins=[-0.01, 0.25, 0.50, 0.70, 1.01],
        labels=["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"],
    ).astype(str)
    dash_df.to_csv(proc_dir / "dashboard_telco_churn.csv", index=False)

    summary = {
        "wrangling": wrangling_report,
        "feature_engineering": fe_validation,
        "feature_selection": {
            "split_shapes": {k: list(v) for k, v in fs_res["split_shapes"].items()},
            "collinear_pairs": fs_res["collinear_pairs"],
            "redundant_numeric_drop": fs_res["redundant_numeric_drop"],
            "redundant_no_internet_dummies": fs_res["redundant_no_internet_dummies"],
            "dropped_collinear_log": fs_res["dropped_collinear_log"],
            "vif_table": fs_res["vif_table"].to_dict(orient="records"),
            "final_selected_features": fs_res["final_selected_features"],
            "model_validation": fs_res["model_validation"],
        },
        "probability_analysis": {
            "descriptive_probabilities": prob_res["descriptive_probabilities"],
            "conditional_probabilities": prob_res["conditional_probabilities"],
            "normality_tests": prob_res["normality_tests"],
        },
        "hypothesis_tests": hyp_res["tests"],
        "pca_analysis": {
            "n_features_clean": pca_res["n_features_clean"],
            "n_features_uncollapsed": pca_res["n_features_uncollapsed"],
            "train_size": pca_res["train_size"],
            "test_size": pca_res["test_size"],
            "uncollapsed_pc1_ev_pct": pca_res["uncollapsed_pc1_ev_pct"],
            "k_kaiser": pca_res["k_kaiser"],
            "k_80_pct": pca_res["k_80_pct"],
            "k_90_pct": pca_res["k_90_pct"],
            "selected_n_components": pca_res["selected_n_components"],
            "selected_cum_variance_pct": pca_res["selected_cum_variance_pct"],
            "test_cum_variance_selected_pct": pca_res["test_cum_variance_selected_pct"],
            "test_reconstruction_r2": pca_res["test_reconstruction_r2"],
            "churn_centroids": pca_res["churn_centroids"].to_dict(),
            "churn_centroids_train": pca_res["churn_centroids_train"].to_dict(),
        },
        "figures": eda_out["figures"] + fs_figs + stats_figs + pca_figs,
    }

    with open(eval_dir / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary


if __name__ == "__main__":
    out = run_all()
    print("Pipeline complete!")
    print("Final selected features:", len(out["feature_selection"]["final_selected_features"]))
    print("Consensus LR ROC-AUC:", out["feature_selection"]["model_validation"]["consensus_model"]["roc_auc"])
    print("PCA selected components (>=80%):", out["pca_analysis"]["selected_n_components"], "->", out["pca_analysis"]["selected_cum_variance_pct"], "%")
    print("Total figures generated:", len(out["figures"]))
