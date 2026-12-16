"""Dashboard Page 3: Churn Risk Analysis."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from shared_data import PALETTE, load_hypothesis_summary, load_l1_drivers, load_pipeline_summary

df: pd.DataFrame = st.session_state["filtered_df"]
summary = load_pipeline_summary()
l1_df = load_l1_drivers()
hyp_df = load_hypothesis_summary()

if df.empty:
    st.warning("No customers match the current filter selection. Click Reset Filters in the sidebar.", title="Empty filter selection")
    st.stop()

fs_val = summary["feature_selection"]["model_validation"]
val_metrics = fs_val["consensus_model"]
oof_metrics = fs_val.get("oof_nested_5fold", val_metrics)
n_sel_feats = fs_val["selected_feature_count"]
st.info(
    f"Probabilities below come from a **validated 5-Fold Nested Cross-Validated Logistic Regression** trained on the {n_sel_feats} consensus non-collinear features "
    f"(Held-out Test ROC-AUC = **{val_metrics['roc_auc']:.4f}**, 5-Fold Nested CV ROC-AUC = **{val_metrics['cv5_roc_auc_mean']:.4f} ± {val_metrics['cv5_roc_auc_std']:.4f}**, "
    f"OOF ROC-AUC = **{oof_metrics['roc_auc']:.4f}**).",
    title="Validated Predictive Scoring Model",
    icon=":material/verified:",
)

# Risk KPIs
high_crit_mask = df["Risk_Tier"].isin(["High Risk", "Critical Risk"])
high_crit_count = int(high_crit_mask.sum())
retained_at_risk = df.loc[high_crit_mask & (df["Churn"] == 0)]
rev_at_risk = float(retained_at_risk["MonthlyCharges"].sum())
avg_pred_prob = float(df["Predicted_Churn_Prob"].mean() * 100)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Mean predicted churn prob", f"{avg_pred_prob:.2f}%", border=True, height="stretch")
k2.metric("High / critical risk users", f"{high_crit_count:,}", border=True, height="stretch")
k3.metric("Retained high-risk targets", f"{len(retained_at_risk):,}", border=True, height="stretch")
k4.metric("Monthly revenue at risk", f"${rev_at_risk:,.0f}", border=True, height="stretch")

# Row 1: Risk Tier Distribution + Predicted Probability Distribution
c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.subheader("Customer risk tier distribution")
        tier_order = ["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"]
        tier_agg = (
            df.groupby("Risk_Tier", as_index=False)
            .agg(Customers=("Churn", "count"), ActualChurnRate=("Churn", "mean"))
        )
        tier_agg["ActualChurnPct"] = (tier_agg["ActualChurnRate"] * 100).round(2)
        tier_chart = (
            alt.Chart(tier_agg)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Risk_Tier:N", sort=tier_order, title="Validated risk tier"),
                y=alt.Y("Customers:Q", title="Customers"),
                color=alt.Color(
                    "Risk_Tier:N",
                    scale=alt.Scale(
                        domain=tier_order,
                        range=[PALETTE["green"], PALETTE["cyan"], PALETTE["amber"], PALETTE["rose"]],
                    ),
                    legend=None,
                ),
                tooltip=["Risk_Tier:N", "Customers:Q", alt.Tooltip("ActualChurnPct:Q", format=".2f", title="Observed Churn (%)")],
            )
            .properties(height=270)
        )
        st.altair_chart(tier_chart, alt="Distribution of customers across validated churn risk tiers")

with c2:
    with st.container(border=True):
        st.subheader("Predicted churn probability vs actual outcome")
        prob_chart = (
            alt.Chart(df)
            .mark_bar(opacity=0.72)
            .encode(
                x=alt.X("Predicted_Churn_Prob:Q", bin=alt.Bin(maxbins=20), title="Predicted churn probability"),
                y=alt.Y("count():Q", stack=None, title="Customers"),
                color=alt.Color(
                    "Churn_Status:N",
                    scale=alt.Scale(domain=["Retained", "Churned"], range=[PALETTE["green"], PALETTE["rose"]]),
                    title="Observed status",
                ),
                tooltip=[alt.Tooltip("Churn_Status:N"), alt.Tooltip("count():Q", format=",", title="Customers")],
            )
            .properties(height=270)
        )
        st.altair_chart(prob_chart, alt="Predicted churn probability separation between retained and churned customers")

# Row 2: Key Churn Indicators (L1 Coefficients) + Retention Opportunities Table
c3, c4 = st.columns(2)
with c3:
    with st.container(border=True):
        st.subheader("Key churn indicators (L1 standardized log-odds)")
        top_l1 = l1_df[l1_df["selected"]].head(12).copy()
        top_l1["Direction"] = top_l1["coef"].apply(lambda x: "Increases Churn" if x > 0 else "Reduces Churn")
        l1_chart = (
            alt.Chart(top_l1)
            .mark_bar(cornerRadius=4)
            .encode(
                y=alt.Y("feature:N", sort=alt.EncodingSortField(field="abs_coef", order="descending"), title=None),
                x=alt.X("coef:Q", title="Standardized log-odds coefficient"),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(domain=["Increases Churn", "Reduces Churn"], range=[PALETTE["rose"], PALETTE["green"]]),
                ),
                tooltip=["feature:N", alt.Tooltip("coef:Q", format=".3f"), "Direction:N"],
            )
            .properties(height=300)
        )
        st.altair_chart(l1_chart, alt="Top 12 L1 logistic regression churn drivers")

with c4:
    with st.container(border=True):
        st.subheader("Top at-risk retained accounts")
        opp = (
            retained_at_risk[
                ["Contract", "InternetService", "PaymentMethod", "tenure", "MonthlyCharges", "ServiceCount", "Predicted_Churn_Prob", "Risk_Tier"]
            ]
            .sort_values("Predicted_Churn_Prob", ascending=False)
            .head(15)
        )
        st.dataframe(
            opp,
            hide_index=True,
            width="stretch",
            height=300,
            alt="Top 15 currently retained customers with highest predicted churn risk",
        )

# Row 3: Actionable Recommendations & Statistical Validation
with st.container(border=True):
    st.subheader("Actionable retention recommendations (grounded in statistical findings)")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.markdown("**1. First-12-Month Onboarding**")
        st.caption("0-12 month subscribers churn at 47.44% vs 9.51% at 49+ months (Cohen's d = -0.852). Trigger proactive check-ins at months 1, 3, and 6.")
    with r2:
        st.markdown("**2. Contract Migration Incentives**")
        st.caption("Month-to-month contracts churn at 42.71% vs 2.83% on 2-year plans (Cramer's V = 0.410). Offer discounted annual upgrades at month 3.")
    with r3:
        st.markdown("**3. Electronic Check to AutoPay**")
        st.caption("Electronic check users churn at 45.29% (49.77% if paperless) vs 15.24%-16.71% on AutoPay. Incentivize credit/bank auto-debit enrollment.")
    with r4:
        st.markdown("**4. Tech Support & Security Bundles**")
        st.caption("Adding TechSupport reduces churn from 41.64% to 15.17% (chi2 = 828.20). Bundle security/support for high-ARPU Fiber optic accounts.")

with st.expander("Statistical hypothesis verification summary (alpha = 0.05)", expanded=False):
    st.dataframe(hyp_df, hide_index=True, width="stretch", alt="Summary of all 8 hypothesis tests")
