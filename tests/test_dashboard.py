"""Automated UI tests for the 3-page Streamlit dashboard using AppTest."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def test_dashboard_all_pages_and_filters():
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    # Default Contract filter is ["All"], returning all 7,043 rows
    contract_widget = at.multiselect(key="flt_contract")
    assert "All" in contract_widget.options
    assert contract_widget.value == ["All"]

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total customers"] == "7,043"
    assert metrics["Churned customers"] == "1,869"
    assert metrics["Retained customers"] == "5,174"
    assert metrics["Overall churn rate"] == "26.54%"
    assert metrics["Customer retention rate"] == "73.46%"

    # Filter by Contract = month-to-month only, verify dynamic KPI update
    at.multiselect(key="flt_contract").set_value(["month-to-month"]).run()
    assert not at.exception
    filtered_metrics = {m.label: m.value for m in at.metric}
    assert filtered_metrics["Total customers"] == "3,875"
    assert filtered_metrics["Overall churn rate"] == "42.71%"

    # Filter further by InternetService = fiber optic
    at.multiselect(key="flt_internet").set_value(["fiber optic"]).run()
    assert not at.exception
    fiber_mtm = {m.label: m.value for m in at.metric}
    assert int(fiber_mtm["Total customers"].replace(",", "")) < 3875

    # Reset Filters button restores ["All"] and 7,043
    at.button(key="btn_reset_filters").click().run()
    assert not at.exception
    assert at.multiselect(key="flt_contract").value == ["All"]
    restored_metrics = {m.label: m.value for m in at.metric}
    assert restored_metrics["Total customers"] == "7,043"

    # Page 2: Customer Behavior
    at.switch_page("app_pages/customer_behavior.py").run()
    assert not at.exception
    assert len(at.metric) == 4
    assert len(at.dataframe) >= 1

    # Page 3: Churn Risk Analysis
    at.switch_page("app_pages/churn_risk_analysis.py").run()
    assert not at.exception
    assert len(at.metric) == 4
    assert len(at.info) >= 1
    assert len(at.dataframe) >= 1
