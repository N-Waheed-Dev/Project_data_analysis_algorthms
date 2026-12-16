"""Main entrypoint for the Telecom Customer Churn Analytics Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from shared_data import init_and_render_sidebar_filters, load_dashboard_data

st.set_page_config(
    page_title="Telecom Customer Churn Analytics",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

df_all = load_dashboard_data()
filtered_df = init_and_render_sidebar_filters(df_all)
st.session_state["filtered_df"] = filtered_df

page = st.navigation(
    [
        st.Page(
            "app_pages/executive_overview.py",
            title="Executive Overview",
            icon=":material/dashboard:",
            help="Executive KPIs and core churn driver comparisons across contracts, payments, tenure, and services.",
        ),
        st.Page(
            "app_pages/customer_behavior.py",
            title="Customer Behavior",
            icon=":material/group:",
            help="Deep-dive into tenure survival, monthly billing exposure, service bundling, and high-risk segments.",
        ),
        st.Page(
            "app_pages/churn_risk_analysis.py",
            title="Churn Risk Analysis",
            icon=":material/shield:",
            help="Validated Logistic Regression risk tiers, key churn indicators, retention opportunities, and recommendations.",
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
st.caption("Telecom Industry Customer Churn Analytics · CS307 Data Analysis & Algorithms")

page.run()
