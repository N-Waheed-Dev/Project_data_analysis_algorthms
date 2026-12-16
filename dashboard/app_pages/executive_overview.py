"""Dashboard Page 1: Executive Overview."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from shared_data import PALETTE

df: pd.DataFrame = st.session_state["filtered_df"]

if df.empty:
    st.warning("No customers match the current filter selection. Click Reset Filters in the sidebar.", title="Empty filter selection")
    st.stop()

# ------------------------------------------------------------------
# KPI Cards (7 required executive metrics)
# ------------------------------------------------------------------
total_customers = len(df)
churned = int((df["Churn"] == 1).sum())
retained = total_customers - churned
churn_rate = churned / total_customers * 100.0
retention_rate = 100.0 - churn_rate
avg_monthly = float(df["MonthlyCharges"].mean())
avg_tenure = float(df["tenure"].mean())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total customers", f"{total_customers:,}", border=True, height="stretch")
k2.metric("Churned customers", f"{churned:,}", border=True, height="stretch")
k3.metric("Retained customers", f"{retained:,}", border=True, height="stretch")
k4.metric("Overall churn rate", f"{churn_rate:.2f}%", border=True, height="stretch")

k5, k6, k7 = st.columns(3)
k5.metric("Customer retention rate", f"{retention_rate:.2f}%", border=True, height="stretch")
k6.metric("Avg monthly charges", f"${avg_monthly:.2f}", border=True, height="stretch")
k7.metric("Avg tenure", f"{avg_tenure:.1f} mo", border=True, height="stretch")


def _churn_rate_bar(col_name: str, title: str, color: str = PALETTE["violet"]) -> alt.Chart:
    agg = (
        df.groupby(col_name, as_index=False)
        .agg(Customers=("Churn", "count"), Churned=("Churn", "sum"), ChurnRate=("Churn", "mean"))
    )
    agg["ChurnPct"] = (agg["ChurnRate"] * 100).round(2)
    agg["RiskBand"] = agg["ChurnPct"].apply(lambda v: "High" if v >= 35 else ("Moderate" if v >= 18 else "Low"))
    return (
        alt.Chart(agg)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
        .encode(
            y=alt.Y(f"{col_name}:N", sort="-x", title=None),
            x=alt.X("ChurnPct:Q", title="Churn rate (%)", scale=alt.Scale(domain=[0, max(55, float(agg["ChurnPct"].max()) * 1.15)])),
            color=alt.Color(
                "RiskBand:N",
                scale=alt.Scale(domain=["High", "Moderate", "Low"], range=[PALETTE["rose"], PALETTE["amber"], PALETTE["green"]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip(f"{col_name}:N", title="Segment"),
                alt.Tooltip("Customers:Q", format=",", title="Customers"),
                alt.Tooltip("Churned:Q", format=",", title="Churned"),
                alt.Tooltip("ChurnPct:Q", format=".2f", title="Churn Rate (%)"),
            ],
        )
        .properties(title=title, height=240)
    )


# Row 1: Churn Distribution Donut + Contract + Payment Method
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        st.subheader("Churn distribution")
        dist_df = df["Churn_Status"].value_counts().reset_index()
        dist_df.columns = ["Status", "Customers"]
        dist_df["Share"] = (dist_df["Customers"] / total_customers * 100).round(2)
        donut = (
            alt.Chart(dist_df)
            .mark_arc(innerRadius=55, outerRadius=95)
            .encode(
                theta=alt.Theta("Customers:Q"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(domain=["Retained", "Churned"], range=[PALETTE["green"], PALETTE["rose"]]),
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("Status:N"),
                    alt.Tooltip("Customers:Q", format=","),
                    alt.Tooltip("Share:Q", format=".2f", title="Share (%)"),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(donut, alt="Churn distribution donut showing retained vs churned share")

with c2:
    with st.container(border=True):
        st.subheader("Churn by contract")
        st.altair_chart(_churn_rate_bar("Contract", "Churn rate by contract type"), alt="Churn rate by contract type")

with c3:
    with st.container(border=True):
        st.subheader("Churn by payment method")
        st.altair_chart(_churn_rate_bar("PaymentMethod", "Churn rate by payment method"), alt="Churn rate by payment method")

# Row 2: Internet Service + Tenure Group + Monthly Charges vs Churn
c4, c5, c6 = st.columns(3)
with c4:
    with st.container(border=True):
        st.subheader("Churn by internet service")
        st.altair_chart(_churn_rate_bar("InternetService", "Churn rate by internet service"), alt="Churn rate by internet service")

with c5:
    with st.container(border=True):
        st.subheader("Churn by tenure group")
        tg_agg = (
            df.groupby("TenureGroup", as_index=False)
            .agg(Customers=("Churn", "count"), Churned=("Churn", "sum"), ChurnRate=("Churn", "mean"))
        )
        tg_agg["ChurnPct"] = (tg_agg["ChurnRate"] * 100).round(2)
        tg_chart = (
            alt.Chart(tg_agg)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("TenureGroup:N", sort=["0-12", "13-24", "25-48", "49+"], title="Tenure group (months)"),
                y=alt.Y("ChurnPct:Q", title="Churn rate (%)"),
                color=alt.value(PALETTE["cyan"]),
                tooltip=["TenureGroup:N", "Customers:Q", "Churned:Q", alt.Tooltip("ChurnPct:Q", format=".2f")],
            )
            .properties(height=240)
        )
        st.altair_chart(tg_chart, alt="Churn rate across customer tenure groups")

with c6:
    with st.container(border=True):
        st.subheader("Monthly charges vs churn")
        mc_box = (
            alt.Chart(df)
            .mark_boxplot(extent="min-max", size=42)
            .encode(
                x=alt.X("Churn_Status:N", title="Churn status"),
                y=alt.Y("MonthlyCharges:Q", title="Monthly charges ($)"),
                color=alt.Color(
                    "Churn_Status:N",
                    scale=alt.Scale(domain=["Retained", "Churned"], range=[PALETTE["green"], PALETTE["rose"]]),
                    legend=None,
                ),
            )
            .properties(height=240)
        )
        st.altair_chart(mc_box, alt="Boxplot comparing monthly charges for retained vs churned customers")

# Row 3: Gender + Senior Citizen + Tech Support + Service Count Distribution
c7, c8, c9, c10 = st.columns(4)
with c7:
    with st.container(border=True):
        st.subheader("Churn by gender")
        st.altair_chart(_churn_rate_bar("gender", "Churn rate by gender"), alt="Churn rate by gender")

with c8:
    with st.container(border=True):
        st.subheader("Churn by senior citizen")
        st.altair_chart(_churn_rate_bar("SeniorCitizen_Label", "Churn rate by senior status"), alt="Churn rate by senior citizen status")

with c9:
    with st.container(border=True):
        st.subheader("Churn by tech support")
        st.altair_chart(_churn_rate_bar("TechSupport", "Churn rate by tech support"), alt="Churn rate by technical support")

with c10:
    with st.container(border=True):
        st.subheader("Service bundle count")
        sc_agg = df.groupby("ServiceCount", as_index=False).agg(Customers=("Churn", "count"), ChurnRate=("Churn", "mean"))
        sc_agg["ChurnPct"] = (sc_agg["ChurnRate"] * 100).round(2)
        sc_chart = (
            alt.Chart(sc_agg)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=PALETTE["lavender"])
            .encode(
                x=alt.X("ServiceCount:O", title="Active add-on services (0-6)"),
                y=alt.Y("Customers:Q", title="Customers"),
                tooltip=["ServiceCount:O", "Customers:Q", alt.Tooltip("ChurnPct:Q", format=".2f", title="Churn Rate (%)")],
            )
            .properties(height=240)
        )
        st.altair_chart(sc_chart, alt="Distribution of active add-on service count per customer")
