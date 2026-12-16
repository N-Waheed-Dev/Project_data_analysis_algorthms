"""Unit tests for probability analysis, NaN handling, Welch ANOVA, and Holm/FDR correction."""

import math
import numpy as np
from scipy import stats

from src.preprocessing import preprocess_telco_data
from src.statistical_analysis import (
    _safe_anderson,
    run_hypothesis_tests,
    run_probability_analysis,
    welch_mean_diff_ci,
    welch_satterthwaite_df,
)


def test_welch_satterthwaite_df_differs_from_pooled():
    clean_df, _ = preprocess_telco_data(output_path=None)
    churn_mc = clean_df.loc[clean_df["Churn"] == 1, "MonthlyCharges"]
    nochurn_mc = clean_df.loc[clean_df["Churn"] == 0, "MonthlyCharges"]

    ci = welch_mean_diff_ci(churn_mc, nochurn_mc)
    pooled_df = len(churn_mc) + len(nochurn_mc) - 2
    assert ci["welch_satterthwaite_df"] < pooled_df
    expected_ws = welch_satterthwaite_df(
        float(churn_mc.var(ddof=1)), len(churn_mc),
        float(nochurn_mc.var(ddof=1)), len(nochurn_mc),
    )
    assert math.isclose(ci["welch_satterthwaite_df"], round(expected_ws, 2), rel_tol=1e-4)

    sp_res = stats.ttest_ind(churn_mc, nochurn_mc, equal_var=False)
    sp_ci = sp_res.confidence_interval(confidence_level=0.95)
    assert math.isclose(ci["ci_95_low"], float(sp_ci.low), abs_tol=0.01)
    assert math.isclose(ci["ci_95_high"], float(sp_ci.high), abs_tol=0.01)


def test_probability_nan_safety_anderson_and_multiplicity():
    clean_df, _ = preprocess_telco_data(output_path=None)
    # Inject NaN into a copy to verify NaN-safe probability & normality handling
    dirty = clean_df.copy()
    dirty.loc[0, "MonthlyCharges"] = np.nan
    ad_res = _safe_anderson(dirty["MonthlyCharges"])
    assert np.isfinite(ad_res["statistic"])
    assert ad_res["normal_at_0_05"] is False

    prob = run_probability_analysis(dirty)
    assert prob["n_total"] == len(clean_df) - 1
    assert prob["normality_tests"]["MonthlyCharges"]["normal_at_0_05"] is False

    hyp = run_hypothesis_tests(clean_df)
    assert len(hyp["tests"]) == 8
    assert all("p_adj_holm" in t and "p_adj_fdr" in t for t in hyp["tests"])
    assert all(t["decision"] == "Reject H0" for t in hyp["tests"])
    assert "Welch" in hyp["tests"][6]["test_selected"]
