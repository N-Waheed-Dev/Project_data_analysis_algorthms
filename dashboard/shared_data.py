"""Shared cached data loaders and filter state helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "dashboard_telco_churn.csv"
SUMMARY_PATH = PROJECT_ROOT / "results" / "evaluation" / "pipeline_summary.json"
L1_PATH = PROJECT_ROOT / "results" / "tables" / "fs_l1_coefficients.csv"
HYP_PATH = PROJECT_ROOT / "results" / "tables" / "stats_hypothesis_summary.csv"

PALETTE = {
    "navy": "#FDF7F8",
    "slate": "#FFFFFF",
    "lavender": "#D495A5",
    "violet": "#B5546E",
    "cyan": "#7E3B4E",
    "white": "#2B1921",
    "muted": "#6E5660",
    "green": "#1F9D68",
    "amber": "#C98A2C",
    "rose": "#D6455D",
}


@st.cache_data
def load_dashboard_data() -> pd.DataFrame:
    """Load the enriched, leakage-free customer churn dataset."""
    df = pd.read_csv(DATA_PATH)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    return df


@st.cache_data
def load_pipeline_summary() -> dict[str, Any]:
    """Load verified statistical and modeling summary metadata."""
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_l1_drivers() -> pd.DataFrame:
    """Load L1 standardized logistic regression coefficients (train-fit)."""
    return pd.read_csv(L1_PATH)


@st.cache_data
def load_hypothesis_summary() -> pd.DataFrame:
    """Load formal hypothesis test summary table."""
    return pd.read_csv(HYP_PATH)


def init_and_render_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Initialize filter state, render all 8 sidebar filters + Reset button, return filtered df."""
    contracts = sorted(df["Contract"].unique().tolist())
    contract_options = ["All"] + contracts
    internets = sorted(df["InternetService"].unique().tolist())
    payments = sorted(df["PaymentMethod"].unique().tolist())
    genders = sorted(df["gender"].unique().tolist())
    seniors = ["No", "Yes"]
    churn_statuses = ["Retained", "Churned"]
    ten_min, ten_max = int(df["tenure"].min()), int(df["tenure"].max())
    mc_min, mc_max = float(df["MonthlyCharges"].min()), float(df["MonthlyCharges"].max())

    defaults = {
        "flt_contract": ["All"],
        "flt_internet": internets,
        "flt_payment": payments,
        "flt_gender": genders,
        "flt_senior": seniors,
        "flt_churn": churn_statuses,
        "flt_tenure": (ten_min, ten_max),
        "flt_monthly": (round(mc_min, 2), round(mc_max, 2)),
    }

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "_prev_contract_sel" not in st.session_state:
        st.session_state["_prev_contract_sel"] = list(st.session_state["flt_contract"])

    def _on_contract_change() -> None:
        prev = st.session_state.get("_prev_contract_sel", ["All"])
        curr = list(st.session_state.get("flt_contract", []))
        if "All" in curr and len(curr) > 1:
            if "All" not in prev:
                curr = ["All"]
            else:
                curr = [c for c in curr if c != "All"]
            st.session_state["flt_contract"] = curr
        st.session_state["_prev_contract_sel"] = list(curr)

    def reset_all_filters() -> None:
        for k, v in defaults.items():
            st.session_state[k] = v
        st.session_state["_prev_contract_sel"] = ["All"]

    with st.sidebar:
        st.markdown("### :material/filter_alt: Interactive Filters")
        st.button(
            "Reset Filters",
            icon=":material/restart_alt:",
            on_click=reset_all_filters,
            width="stretch",
            type="secondary",
            key="btn_reset_filters",
        )

        sel_contract = st.multiselect(
            "Contract type",
            options=contract_options,
            key="flt_contract",
            on_change=_on_contract_change,
        )
        sel_internet = st.multiselect(
            "Internet service",
            options=internets,
            key="flt_internet",
        )
        sel_payment = st.multiselect(
            "Payment method",
            options=payments,
            key="flt_payment",
        )
        sel_gender = st.pills(
            "Gender",
            options=genders,
            selection_mode="multi",
            key="flt_gender",
        )
        sel_senior = st.pills(
            "Senior citizen",
            options=seniors,
            selection_mode="multi",
            key="flt_senior",
        )
        sel_churn = st.pills(
            "Churn status",
            options=churn_statuses,
            selection_mode="multi",
            key="flt_churn",
        )
        sel_tenure = st.slider(
            "Tenure range (months)",
            min_value=ten_min,
            max_value=ten_max,
            key="flt_tenure",
        )
        sel_monthly = st.slider(
            "Monthly charges ($)",
            min_value=round(mc_min, 2),
            max_value=round(mc_max, 2),
            key="flt_monthly",
        )

    effective_contracts = contracts if "All" in sel_contract else sel_contract
    mask = (
        df["Contract"].isin(effective_contracts)
        & df["InternetService"].isin(sel_internet)
        & df["PaymentMethod"].isin(sel_payment)
        & df["gender"].isin(sel_gender)
        & df["SeniorCitizen_Label"].isin(sel_senior)
        & df["Churn_Status"].isin(sel_churn)
        & df["tenure"].between(sel_tenure[0], sel_tenure[1])
        & df["MonthlyCharges"].between(sel_monthly[0], sel_monthly[1])
    )
    filtered = df.loc[mask].copy()

    summary = load_pipeline_summary()
    oof_auc = summary["feature_selection"]["model_validation"].get("oof_nested_5fold", {}).get(
        "roc_auc", summary["feature_selection"]["model_validation"]["consensus_model"]["roc_auc"]
    )
    with st.sidebar:
        st.divider()
        st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** customers ({len(filtered)/len(df)*100:.1f}%)")
        st.caption(f"Model: 5-Fold Nested CV Logistic Regression (OOF AUC {oof_auc:.4f})")

    return filtered
