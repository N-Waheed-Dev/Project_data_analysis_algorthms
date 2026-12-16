"""Exploratory Data Analysis (EDA) visualizations and summary tables.

Generates high-resolution, publication-grade figures (300 DPI) and verified
summary tables directly from the cleaned and engineered telecom dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIG_DIR = PROJECT_ROOT / "results" / "figures"
DEFAULT_TAB_DIR = PROJECT_ROOT / "results" / "tables"

PALETTE_CHURN = {"Retained": "#34D399", "Churned": "#FB7185"}
PALETTE_NAVY = "#151B2B"
PALETTE_VIOLET = "#8B5CF6"
PALETTE_CYAN = "#67D5E8"
PALETTE_AMBER = "#FBBF24"

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def compute_eda_tables(df_fe: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute exact summary tables for all 15 EDA dimensions."""
    tables: dict[str, pd.DataFrame] = {}

    # 1. Overall churn summary
    counts = df_fe["Churn"].value_counts().sort_index()
    tables["overall_churn"] = pd.DataFrame({
        "Status": ["Retained (0)", "Churned (1)"],
        "Customers": [int(counts.get(0, 0)), int(counts.get(1, 0))],
        "Percentage": [
            round(float(counts.get(0, 0) / len(df_fe) * 100), 2),
            round(float(counts.get(1, 0) / len(df_fe) * 100), 2),
        ],
    })

    # 2. Numeric summaries by churn
    num_summary = (
        df_fe.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "ServiceCount"]]
        .agg(["mean", "median", "std", "min", "max"])
        .round(2)
    )
    tables["numeric_by_churn"] = num_summary

    # 3. Categorical churn-rate breakdowns
    cat_dims = [
        "Contract", "PaymentMethod", "InternetService", "TechSupport",
        "OnlineSecurity", "TenureGroup", "gender", "SeniorCitizen",
        "Partner", "Dependents", "PaperlessBilling", "PhoneService", "MultipleLines",
    ]
    breakdown_rows = []
    for col in cat_dims:
        grp = df_fe.groupby(col)["Churn"].agg(["count", "sum", "mean"]).reset_index()
        grp = grp.rename(columns={col: "Category", "count": "Total_Customers", "sum": "Churned_Customers", "mean": "Churn_Rate"})
        grp["Feature"] = col
        grp["Share_Pct"] = (grp["Total_Customers"] / len(df_fe) * 100).round(2)
        grp["Churn_Rate_Pct"] = (grp["Churn_Rate"] * 100).round(2)
        grp["Retained_Customers"] = grp["Total_Customers"] - grp["Churned_Customers"]
        breakdown_rows.append(
            grp[["Feature", "Category", "Total_Customers", "Share_Pct", "Churned_Customers", "Retained_Customers", "Churn_Rate_Pct"]]
        )
    tables["categorical_churn_breakdown"] = pd.concat(breakdown_rows, ignore_index=True)

    # 4. Contract x InternetService churn matrix
    tables["contract_internet_churn"] = (
        df_fe.pivot_table(index="Contract", columns="InternetService", values="Churn", aggfunc="mean")
        .mul(100)
        .round(2)
    )

    # 5. ServiceCount churn breakdown
    tables["service_count_churn"] = (
        df_fe.groupby("ServiceCount")["Churn"]
        .agg(Total_Customers="count", Churned_Customers="sum", Churn_Rate="mean")
        .assign(Churn_Rate_Pct=lambda x: (x["Churn_Rate"] * 100).round(2))
        .reset_index()
    )

    # 6. Numeric correlation matrix
    corr_cols = [
        "tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend",
        "ServiceCount", "IsLongContract", "PaperlessAndElectronic",
        "HasTechSupportOrSecurity", "HasInternet", "HasAutoPay", "Churn",
    ]
    tables["numeric_correlation"] = df_fe[corr_cols].corr().round(4)

    return tables


def generate_eda_figures(
    df_fe: pd.DataFrame,
    fig_dir: str | Path = DEFAULT_FIG_DIR,
    tab_dir: str | Path = DEFAULT_TAB_DIR,
) -> dict[str, Any]:
    """Create and save all EDA charts and summary CSV tables."""
    fig_path = Path(fig_dir)
    tab_path = Path(tab_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    tab_path.mkdir(parents=True, exist_ok=True)

    df_plot = df_fe.copy()
    df_plot["Churn_Status"] = df_plot["Churn"].map({0: "Retained", 1: "Churned"})
    df_plot["Senior_Label"] = df_plot["SeniorCitizen"].astype(str).map({"0": "Non-Senior", "1": "Senior"})

    tables = compute_eda_tables(df_fe)
    tables["overall_churn"].to_csv(tab_path / "eda_overall_churn.csv", index=False)
    tables["categorical_churn_breakdown"].to_csv(tab_path / "eda_categorical_breakdown.csv", index=False)
    tables["contract_internet_churn"].to_csv(tab_path / "eda_contract_internet_matrix.csv")
    tables["service_count_churn"].to_csv(tab_path / "eda_service_count_churn.csv", index=False)
    tables["numeric_correlation"].to_csv(tab_path / "eda_numeric_correlation.csv")

    saved_figures: list[str] = []

    # ------------------------------------------------------------------
    # Fig 1: Overall Churn Distribution (Count Bar + Donut Chart)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    counts = df_plot["Churn_Status"].value_counts().reindex(["Retained", "Churned"])
    bars = axes[0].bar(counts.index, counts.values, color=[PALETTE_CHURN["Retained"], PALETTE_CHURN["Churned"]], width=0.55, edgecolor="#1E293B")
    axes[0].set_title("Customer Count by Churn Status", fontweight="bold")
    axes[0].set_ylabel("Number of Customers")
    axes[0].set_xlabel("Churn Status")
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 90, f"{int(b.get_height()):,}", ha="center", fontweight="bold")

    wedges, texts, autotexts = axes[1].pie(
        counts.values,
        labels=counts.index,
        autopct="%1.2f%%",
        startangle=140,
        colors=[PALETTE_CHURN["Retained"], PALETTE_CHURN["Churned"]],
        wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
        explode=[0, 0.05],
    )
    for at in autotexts:
        at.set_fontweight("bold")
    axes[1].set_title("Overall Churn Rate Share (%)", fontweight="bold")
    fig.suptitle("Customer Churn Overview (N = 7,043 Telecom Customers)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p1 = fig_path / "eda_01_churn_distribution.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figures.append(str(p1))

    # ------------------------------------------------------------------
    # Fig 2: Tenure Distribution, Survival Curve, and Churn by TenureGroup
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    sns.histplot(data=df_plot, x="tenure", hue="Churn_Status", bins=36, kde=True, palette=PALETTE_CHURN, alpha=0.55, ax=axes[0])
    axes[0].axvspan(0, 12, color="#FB7185", alpha=0.10, label="High-Risk Window (0-12m)")
    axes[0].set_title("Tenure Histogram by Churn Status", fontweight="bold")
    axes[0].set_xlabel("Tenure (Months)")
    axes[0].set_ylabel("Customer Count")

    sorted_ten = np.sort(df_plot["tenure"].values)[::-1]
    pct_active = np.arange(1, len(sorted_ten) + 1) / len(sorted_ten) * 100
    axes[1].plot(sorted_ten, pct_active, color=PALETTE_VIOLET, linewidth=2.5)
    axes[1].set_title("Customer Tenure Survival Curve", fontweight="bold")
    axes[1].set_xlabel("Tenure (Months)")
    axes[1].set_ylabel("Customers Reaching >= T Months (%)")

    tg_order = ["0-12", "13-24", "25-48", "49+"]
    tg_rates = df_plot.groupby("TenureGroup")["Churn"].mean().reindex(tg_order) * 100
    bars = axes[2].bar(tg_order, tg_rates.values, color=["#FB7185", "#FBBF24", "#67D5E8", "#34D399"], edgecolor="#1E293B")
    axes[2].set_title("Churn Rate by Tenure Group", fontweight="bold")
    axes[2].set_xlabel("Tenure Group (Months)")
    axes[2].set_ylabel("Churn Rate (%)")
    for b in bars:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", fontweight="bold")

    fig.suptitle("Customer Lifecycle & Tenure Churn Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p2 = fig_path / "eda_02_tenure_analysis.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figures.append(str(p2))

    # ------------------------------------------------------------------
    # Fig 3: MonthlyCharges & TotalCharges (Histogram, Box, Violin)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(data=df_plot, x="MonthlyCharges", hue="Churn_Status", bins=35, kde=True, palette=PALETTE_CHURN, alpha=0.55, ax=axes[0, 0])
    axes[0, 0].axvline(df_plot["MonthlyCharges"].mean(), color=PALETTE_NAVY, linestyle="--", label=f"Mean (${df_plot['MonthlyCharges'].mean():.2f})")
    axes[0, 0].set_title("Monthly Charges Distribution by Churn", fontweight="bold")
    axes[0, 0].set_xlabel("Monthly Charges ($)")

    sns.violinplot(data=df_plot, x="Churn_Status", y="MonthlyCharges", hue="Churn_Status", palette=PALETTE_CHURN, legend=False, inner="box", ax=axes[0, 1])
    axes[0, 1].set_title("Monthly Charges Violin & Boxplot by Churn", fontweight="bold")
    axes[0, 1].set_xlabel("Churn Status")
    axes[0, 1].set_ylabel("Monthly Charges ($)")

    ret_tc = df_plot.loc[df_plot["Churn_Status"] == "Retained", "TotalCharges"].values
    chu_tc = df_plot.loc[df_plot["Churn_Status"] == "Churned", "TotalCharges"].values
    bp = axes[1, 0].boxplot(
        [ret_tc, chu_tc],
        tick_labels=["Retained", "Churned"],
        orientation="vertical",
        patch_artist=True,
        widths=0.5,
    )
    for patch, color in zip(bp["boxes"], [PALETTE_CHURN["Retained"], PALETTE_CHURN["Churned"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("#151B2B")
        med.set_linewidth(2)
    axes[1, 0].set_title("Total Charges Boxplot by Churn", fontweight="bold")
    axes[1, 0].set_xlabel("Churn Status")
    axes[1, 0].set_ylabel("Total Charges ($)")

    sample_sc = df_plot.sample(n=min(2000, len(df_plot)), random_state=42)
    sns.scatterplot(data=sample_sc, x="tenure", y="MonthlyCharges", hue="Churn_Status", palette=PALETTE_CHURN, alpha=0.55, s=28, ax=axes[1, 1])
    axes[1, 1].set_title("Tenure vs. Monthly Charges (n=2,000 Sample)", fontweight="bold")
    axes[1, 1].set_xlabel("Tenure (Months)")
    axes[1, 1].set_ylabel("Monthly Charges ($)")

    fig.suptitle("Pricing Exposure: Monthly Charges & Total Charges vs. Churn", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    p3 = fig_path / "eda_03_charges_analysis.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figures.append(str(p3))

    # ------------------------------------------------------------------
    # Fig 4: Contract, Payment Method, Internet Service & Tech Support Churn Rates
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    cat_panels = [
        ("Contract", "Churn Rate by Contract Type", axes[0, 0]),
        ("PaymentMethod", "Churn Rate by Payment Method", axes[0, 1]),
        ("InternetService", "Churn Rate by Internet Service", axes[1, 0]),
        ("TechSupport", "Churn Rate by Technical Support", axes[1, 1]),
    ]
    for col, title, ax in cat_panels:
        order = (
            df_plot.groupby(col)["Churn"].mean().sort_values(ascending=False).index.tolist()
        )
        rates = df_plot.groupby(col)["Churn"].mean().reindex(order) * 100
        cnts = df_plot[col].value_counts().reindex(order)
        colors = [PALETTE_CHURN["Churned"] if r >= 30 else PALETTE_AMBER if r >= 18 else PALETTE_CHURN["Retained"] for r in rates.values]
        bars = ax.bar(range(len(order)), rates.values, color=colors, edgecolor="#1E293B", width=0.58)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([s.title() for s in order], rotation=15, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, max(rates.values) * 1.22)
        for i, b in enumerate(bars):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.9,
                f"{b.get_height():.1f}%\n(n={cnts.iloc[i]:,})",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle("Core Categorical Churn Drivers: Contract, Billing, Internet & Support", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    p4 = fig_path / "eda_04_categorical_churn_rates.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figures.append(str(p4))

    # ------------------------------------------------------------------
    # Fig 5: Demographics (Gender, SeniorCitizen, Partner, Dependents) + ServiceCount
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    demo_rows = []
    for col, label_map in [
        ("gender", {"female": "Female", "male": "Male"}),
        ("Senior_Label", {"Non-Senior": "Non-Senior", "Senior": "Senior Citizen"}),
        ("Partner", {"yes": "Has Partner", "no": "No Partner"}),
        ("Dependents", {"yes": "Has Dependents", "no": "No Dependents"}),
    ]:
        for k, v in label_map.items():
            sub = df_plot[df_plot[col] == k]
            demo_rows.append({"Segment": v, "Churn_Rate": sub["Churn"].mean() * 100, "Count": len(sub)})
    demo_df = pd.DataFrame(demo_rows)
    bars = axes[0].barh(demo_df["Segment"], demo_df["Churn_Rate"], color=PALETTE_VIOLET, edgecolor="#1E293B")
    axes[0].set_title("Demographic Churn Rate Comparison", fontweight="bold")
    axes[0].set_xlabel("Churn Rate (%)")
    axes[0].set_xlim(0, 52)
    for b in bars:
        axes[0].text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontweight="bold")

    sc_df = tables["service_count_churn"]
    axes[1].plot(sc_df["ServiceCount"], sc_df["Churn_Rate_Pct"], marker="o", linewidth=2.5, markersize=8, color=PALETTE_CHURN["Churned"])
    axes[1].fill_between(sc_df["ServiceCount"], sc_df["Churn_Rate_Pct"], alpha=0.15, color=PALETTE_CHURN["Churned"])
    axes[1].set_title("Churn Rate by Add-On Service Count (0-6)", fontweight="bold")
    axes[1].set_xlabel("Number of Active Add-On Services")
    axes[1].set_ylabel("Churn Rate (%)")
    for _, r in sc_df.iterrows():
        axes[1].text(r["ServiceCount"], r["Churn_Rate_Pct"] + 1.2, f"{r['Churn_Rate_Pct']:.1f}%", ha="center", fontsize=9, fontweight="bold")

    sns.heatmap(tables["contract_internet_churn"], annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "Churn Rate (%)"}, ax=axes[2])
    axes[2].set_title("Churn Rate (%): Contract x Internet", fontweight="bold")
    axes[2].set_xlabel("Internet Service")
    axes[2].set_ylabel("Contract Type")

    fig.suptitle("Demographics, Service Bundle Depth, and Interaction Effects", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p5 = fig_path / "eda_05_demographics_services.png"
    fig.savefig(p5, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figures.append(str(p5))

    # ------------------------------------------------------------------
    # Fig 6: Numeric & Engineered Feature Correlation Heatmap
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 8.5))
    corr_mat = tables["numeric_correlation"]
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Numeric, Engineered Features & Churn Target", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    p6 = fig_path / "eda_06_correlation_heatmap.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_figures.append(str(p6))

    return {
        "tables": tables,
        "figures": saved_figures,
    }


if __name__ == "__main__":
    from src.preprocessing import preprocess_telco_data
    from src.feature_engineering import engineer_features

    clean_df, _ = preprocess_telco_data(output_path=None)
    fe_df = engineer_features(clean_df)
    out = generate_eda_figures(fe_df)
    print("Generated EDA figures:", len(out["figures"]))
    for f in out["figures"]:
        print(" -", f)
