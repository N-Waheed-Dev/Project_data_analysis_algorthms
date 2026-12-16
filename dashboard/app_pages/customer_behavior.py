"""Dashboard Page 2: Customer Behavior."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from shared_data import PALETTE

df: pd.DataFrame = st.session_state["filtered_df"]

if df.empty:
    st.warning("No customers match the current filter selection. Click Reset Filters in the sidebar.", title="Empty filter selection")
    st.stop()

# Top Behavioral KPIs
long_contract_pct = float(df["IsLongContract"].mean() * 100)
autopay_pct = float(df["HasAutoPay"].mean() * 100)
paperless_elec_pct = float(df["PaperlessAndElectronic"].mean() * 100)
avg_services = float(df["ServiceCount"].mean())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Long-term contract share", f"{long_contract_pct:.1f}%", border=True, height="stretch")
k2.metric("AutoPay adoption", f"{autopay_pct:.1f}%", border=True, height="stretch")
k3.metric("Paperless + e-check share", f"{paperless_elec_pct:.1f}%", border=True, height="stretch")
k4.metric("Avg add-on services", f"{avg_services:.2f} / 6", border=True, height="stretch")

# Row 1: Tenure Distribution by Churn + Monthly Charges Density
col1, col2 = st.columns(2)
with col1:
    with st.container(border=True):
        st.subheader("Tenure behavior by churn status")
        ten_hist = (
            alt.Chart(df)
            .mark_bar(opacity=0.72)
            .encode(
                x=alt.X("tenure:Q", bin=alt.Bin(maxbins=24), title="Tenure (months)"),
                y=alt.Y("count():Q", stack=None, title="Customers"),
                color=alt.Color(
                    "Churn_Status:N",
                    scale=alt.Scale(domain=["Retained", "Churned"], range=[PALETTE["green"], PALETTE["rose"]]),
                    title="Status",
                ),
                tooltip=[alt.Tooltip("Churn_Status:N"), alt.Tooltip("count():Q", format=",", title="Customers")],
            )
            .properties(height=280)
        )
        st.altair_chart(ten_hist, alt="Overlaid histogram of customer tenure by churn status")

with col2:
    with st.container(border=True):
        st.subheader("Monthly charges distribution by churn")
        mc_hist = (
            alt.Chart(df)
            .mark_area(opacity=0.55, interpolate="monotone")
            .encode(
                x=alt.X("MonthlyCharges:Q", bin=alt.Bin(maxbins=25), title="Monthly charges ($)"),
                y=alt.Y("count():Q", stack=None, title="Customers"),
                color=alt.Color(
                    "Churn_Status:N",
                    scale=alt.Scale(domain=["Retained", "Churned"], range=[PALETTE["green"], PALETTE["rose"]]),
                    title="Status",
                ),
                tooltip=[alt.Tooltip("Churn_Status:N"), alt.Tooltip("count():Q", format=",", title="Customers")],
            )
            .properties(height=280)
        )
        st.altair_chart(mc_hist, alt="Monthly charges density by churn status")

# Row 2: Contract x Internet Heatmap + Service Count Churn Curve
col3, col4 = st.columns(2)
with col3:
    with st.container(border=True):
        st.subheader("Contract & internet segmentation heatmap")
        hm = (
            df.groupby(["Contract", "InternetService"], as_index=False)
            .agg(Customers=("Churn", "count"), ChurnRate=("Churn", "mean"))
        )
        hm["ChurnPct"] = (hm["ChurnRate"] * 100).round(1)
        heatmap = (
            alt.Chart(hm)
            .mark_rect(cornerRadius=4)
            .encode(
                x=alt.X("InternetService:N", title="Internet service"),
                y=alt.Y("Contract:N", title="Contract type"),
                color=alt.Color(
                    "ChurnPct:Q",
                    scale=alt.Scale(range=["#FDF7F8", "#E6BAC6", "#B5546E", "#7E3B4E"]),
                    title="Churn %",
                ),
                tooltip=["Contract:N", "InternetService:N", "Customers:Q", alt.Tooltip("ChurnPct:Q", format=".1f", title="Churn Rate (%)")],
            )
            .properties(height=260)
        )
        text = heatmap.mark_text(fontWeight="bold").encode(
            text=alt.Text("ChurnPct:Q", format=".1f"),
            color=alt.condition(alt.datum.ChurnPct > 28, alt.value("#FFFFFF"), alt.value("#2B1921")),
        )
        st.altair_chart(heatmap + text, alt="Churn rate heatmap across contract types and internet tiers")

with col4:
    with st.container(border=True):
        st.subheader("Service bundle depth vs churn rate")
        sc = (
            df.groupby("ServiceCount", as_index=False)
            .agg(Customers=("Churn", "count"), ChurnRate=("Churn", "mean"))
        )
        sc["ChurnPct"] = (sc["ChurnRate"] * 100).round(2)
        line = (
            alt.Chart(sc)
            .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=3, color=PALETTE["cyan"])
            .encode(
                x=alt.X("ServiceCount:O", title="Active add-on services (0-6)"),
                y=alt.Y("ChurnPct:Q", title="Churn rate (%)"),
                tooltip=["ServiceCount:O", "Customers:Q", alt.Tooltip("ChurnPct:Q", format=".2f")],
            )
            .properties(height=260)
        )
        st.altair_chart(line, alt="Churn rate trajectory across add-on service counts")

# Row 3: Payment Behavior + High-Risk Behavioral Patterns Table
with st.container(border=True):
    st.subheader("High-risk customer behavioral patterns")
    seg = (
        df.groupby(["Contract", "InternetService", "PaymentMethod"], as_index=False)
        .agg(
            Customers=("Churn", "count"),
            Churned=("Churn", "sum"),
            ChurnRate=("Churn", "mean"),
            AvgMonthlyCharges=("MonthlyCharges", "mean"),
            AvgTenure=("tenure", "mean"),
        )
    )
    seg["Churn Rate (%)"] = (seg["ChurnRate"] * 100).round(2)
    seg["Avg Monthly ($)"] = seg["AvgMonthlyCharges"].round(2)
    seg["Avg Tenure (mo)"] = seg["AvgTenure"].round(1)
    top_patterns = seg[seg["Customers"] >= 20].sort_values("Churn Rate (%)", ascending=False).head(12)
    st.dataframe(
        top_patterns[["Contract", "InternetService", "PaymentMethod", "Customers", "Churned", "Churn Rate (%)", "Avg Monthly ($)", "Avg Tenure (mo)"]],
        hide_index=True,
        width="stretch",
        alt="Top high-risk customer behavioral segments with at least 20 customers",
    )
