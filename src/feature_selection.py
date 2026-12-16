"""Feature selection, multicollinearity pruning, leakage-free CV/OOF validation, and complexity analysis.

All scalers, encoders, selectors, and multicollinearity filters are fit strictly
on training data (never leaking validation or test folds), with explicit checks
against target-derived columns and singular/collinear feature subsets.
"""

from __future__ import annotations

import inspect
import time
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import RFE, SelectKBest, chi2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

FORBIDDEN_TARGET_COLUMNS = {"Churn", "Churn_Label", "churn_label", "Churn_Probability", "Predicted_Churn_Prob"}


def _assert_no_target_leakage(X: pd.DataFrame) -> None:
    """Verify no target or target-derived column is present in feature matrix X."""
    leaked = set(X.columns) & FORBIDDEN_TARGET_COLUMNS
    if leaked:
        raise ValueError(f"Target leakage detected in X columns: {sorted(leaked)}")


def _make_logistic_regression(
    l1: bool = False,
    c_val: float = 0.25,
    max_iter: int = 3000,
    random_state: int = 42,
) -> LogisticRegression:
    """Create a LogisticRegression instance compatible and warning-free across sklearn 1.5–1.10+."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    ver = tuple(int(p) for p in sklearn.__version__.split(".")[:2])
    kwargs: dict[str, Any] = {"max_iter": max_iter, "random_state": random_state}

    if l1:
        if "penalty" in params:
            if ver < (1, 8):
                kwargs.update({"penalty": "l1", "solver": "liblinear", "C": c_val})
            else:
                kwargs.update({"l1_ratio": 1.0, "solver": "liblinear", "C": c_val})
        else:
            # sklearn >= 1.10 deprecates C and liblinear in favor of alpha and newton-cd
            kwargs.update({"l1_ratio": 1.0, "solver": "newton-cd", "alpha": 1.0 / c_val})
    else:
        if "penalty" in params and ver < (1, 8):
            kwargs.update({"penalty": "l2", "solver": "lbfgs"})
        else:
            kwargs.update({"l1_ratio": 0.0, "solver": "lbfgs"})

    return LogisticRegression(**kwargs)


def build_preprocessors(X: pd.DataFrame) -> tuple[ColumnTransformer, ColumnTransformer, list[str], list[str]]:
    """Construct leakage-safe StandardScaler and MinMaxScaler ColumnTransformers."""
    _assert_no_target_leakage(X)
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    preprocess_std = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    preprocess_mm = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", MinMaxScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    return preprocess_std, preprocess_mm, num_cols, cat_cols


def get_transformed_feature_names(preprocessor: ColumnTransformer, cat_cols: list[str]) -> np.ndarray:
    """Extract ordered feature names after ColumnTransformer fit."""
    num_features = preprocessor.named_transformers_["num"].get_feature_names_out()
    cat_ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    cat_features = cat_ohe.get_feature_names_out(cat_cols)
    return np.concatenate([num_features, cat_features])


def compute_vif_table(X_mat: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    """Compute exact Variance Inflation Factor (VIF) for each column via OLS R^2."""
    vifs = []
    n_cols = X_mat.shape[1]
    for j in range(n_cols):
        if n_cols == 1:
            vifs.append(1.0)
            continue
        y_j = X_mat[:, j]
        X_other = np.delete(X_mat, j, axis=1)
        X_design = np.column_stack([np.ones(len(y_j)), X_other])
        coef, _, _, _ = np.linalg.lstsq(X_design, y_j, rcond=None)
        y_hat = X_design @ coef
        ss_res = float(np.sum((y_j - y_hat) ** 2))
        ss_tot = float(np.sum((y_j - np.mean(y_j)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
        vif = 1.0 / max(1.0 - r2, 1e-12)
        vifs.append(vif)
    return pd.DataFrame({
        "feature": feature_names,
        "vif": [round(float(v), 3) if v < 1e6 else float("inf") for v in vifs],
    }).sort_values("vif", ascending=False).reset_index(drop=True)


def prune_multicollinearity(
    X_std: np.ndarray,
    all_names: list[str],
    candidate_features: list[str],
    redundant_numeric_drop: list[str],
    no_internet_cols: list[str],
    votes_map: dict[str, int],
    vif_threshold: float = 10.0,
) -> tuple[list[str], list[dict[str, Any]], pd.DataFrame, float]:
    """Prune redundant numeric pairs, duplicate no-internet dummies, and high-VIF collinear columns."""
    dropped_log: list[dict[str, Any]] = []
    has_continuous_tenure = "tenure" in candidate_features
    kept = []
    for f in candidate_features:
        if f in no_internet_cols:
            dropped_log.append({"feature": f, "reason": "Duplicate no-internet-service OHE indicator"})
        elif f in redundant_numeric_drop:
            dropped_log.append({"feature": f, "reason": "Pairwise numeric collinearity > threshold"})
        elif has_continuous_tenure and f.startswith("TenureGroup_"):
            dropped_log.append({"feature": f, "reason": "Discretized bin superseded by continuous 'tenure'"})
        else:
            kept.append(f)

    # Iteratively prune features exceeding VIF threshold (keeping higher-consensus features on ties)
    while len(kept) > 1:
        idx = [all_names.index(f) for f in kept]
        sub_mat = X_std[:, idx]
        vif_df = compute_vif_table(sub_mat, kept)
        max_vif = float(vif_df.iloc[0]["vif"])
        if max_vif <= vif_threshold:
            break
        # Tie-breaker: drop lowest consensus votes first, or derived/composite flags before core drivers
        derived_priority = {
            "HasInternet": 0,
            "IsLongContract": 1,
            "TotalCharges": 2,
            "TenureGroup_0-12": 3,
            "TenureGroup_49+": 4,
            "HasAutoPay": 5,
            "PaperlessAndElectronic": 6,
            "tenure": 20,
            "MonthlyCharges": 20,
        }
        # Pick among features with VIF > vif_threshold (prioritizing dropping derived/redundant ones)
        over_thresh = vif_df[vif_df["vif"] > vif_threshold]["feature"].tolist()
        drop_feat = min(
            over_thresh,
            key=lambda fn: (
                0 if float(vif_df.loc[vif_df["feature"] == fn, "vif"].iloc[0]) == float("inf") else 1,
                derived_priority.get(fn, 10),
                votes_map.get(fn, 0),
                fn,
            ),
        )
        drop_vif = float(vif_df.loc[vif_df["feature"] == drop_feat, "vif"].iloc[0])
        kept.remove(drop_feat)
        dropped_log.append({"feature": drop_feat, "reason": f"Multicollinearity pruning (VIF={drop_vif:.2f} > {vif_threshold})"})

    final_idx = [all_names.index(f) for f in kept]
    final_mat = X_std[:, final_idx]
    final_vif_df = compute_vif_table(final_mat, kept)
    cond_num = float(np.linalg.cond(final_mat)) if len(kept) > 0 else 0.0
    return kept, dropped_log, final_vif_df, round(cond_num, 2)


def select_features_on_train(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    k_chi2: int = 15,
    n_rfe: int = 15,
    l1_c: float = 0.25,
    corr_threshold: float = 0.85,
    vif_threshold: float = 10.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit preprocessing, all 4 selectors, consensus, and VIF pruning strictly on (X_tr, y_tr)."""
    preprocess_std, preprocess_mm, num_cols, cat_cols = build_preprocessors(X_tr)

    t0 = time.perf_counter()
    X_tr_std = preprocess_std.fit_transform(X_tr)
    feature_names_std = list(get_transformed_feature_names(preprocess_std, cat_cols))
    X_tr_mm = preprocess_mm.fit_transform(X_tr)
    feature_names_mm = list(get_transformed_feature_names(preprocess_mm, cat_cols))
    prep_time = time.perf_counter() - t0

    # 1. Pearson Correlation (numeric)
    t0 = time.perf_counter()
    train_num_df = X_tr[num_cols].copy()
    train_num_df["Churn"] = y_tr.values
    corr_with_target = train_num_df.corr(numeric_only=True)["Churn"].drop("Churn")
    corr_abs_sorted = corr_with_target.abs().sort_values(ascending=False)
    corr_table = pd.DataFrame({
        "feature": corr_abs_sorted.index,
        "pearson_r": [round(float(corr_with_target[f]), 4) for f in corr_abs_sorted.index],
        "abs_r": [round(float(corr_abs_sorted[f]), 4) for f in corr_abs_sorted.index],
    })
    corr_selected = corr_table.loc[corr_table["abs_r"] >= 0.15, "feature"].tolist()

    corr_num = X_tr[num_cols].corr(numeric_only=True).abs()
    upper = corr_num.where(np.triu(np.ones(corr_num.shape), k=1).astype(bool))
    collinear_pairs = []
    redundant_numeric_drop = []
    for col in upper.columns:
        for row in upper.index:
            val = upper.loc[row, col]
            if pd.notna(val) and val > corr_threshold:
                collinear_pairs.append({"feature_a": row, "feature_b": col, "abs_r": round(float(val), 4)})
                # Drop whichever of the pair has smaller |r| with Churn
                r_row = abs(float(corr_with_target.get(row, 0.0)))
                r_col = abs(float(corr_with_target.get(col, 0.0)))
                to_drop = col if r_row >= r_col else row
                if to_drop not in redundant_numeric_drop:
                    redundant_numeric_drop.append(to_drop)
    corr_time = time.perf_counter() - t0

    # 2. Chi-Square (MinMax + OHE)
    t0 = time.perf_counter()
    chi2_selector = SelectKBest(score_func=chi2, k=min(k_chi2, X_tr_mm.shape[1]))
    chi2_selector.fit(X_tr_mm, y_tr)
    chi2_df = pd.DataFrame({
        "feature": feature_names_mm,
        "chi2_score": np.round(chi2_selector.scores_, 4),
        "p_value": chi2_selector.pvalues_,
        "selected": chi2_selector.get_support(),
    }).sort_values("chi2_score", ascending=False).reset_index(drop=True)
    chi2_selected = chi2_df.loc[chi2_df["selected"], "feature"].tolist()
    chi2_time = time.perf_counter() - t0

    # 3. RFE (Logistic Regression)
    t0 = time.perf_counter()
    base_lr = _make_logistic_regression(l1=False, random_state=random_state)
    rfe = RFE(estimator=base_lr, n_features_to_select=min(n_rfe, X_tr_std.shape[1]), step=1)
    rfe.fit(X_tr_std, y_tr)
    rfe_df = pd.DataFrame({
        "feature": feature_names_std,
        "rfe_rank": rfe.ranking_,
        "selected": rfe.get_support(),
    }).sort_values(["rfe_rank", "feature"]).reset_index(drop=True)
    rfe_selected = rfe_df.loc[rfe_df["selected"], "feature"].tolist()
    rfe_time = time.perf_counter() - t0

    # 4. Embedded L1 Logistic Regression
    t0 = time.perf_counter()
    l1_lr = _make_logistic_regression(l1=True, c_val=l1_c, random_state=random_state)
    l1_lr.fit(X_tr_std, y_tr)
    l1_coefs = l1_lr.coef_.ravel()
    l1_df = pd.DataFrame({
        "feature": feature_names_std,
        "coef": np.round(l1_coefs, 4),
        "abs_coef": np.round(np.abs(l1_coefs), 4),
        "selected": np.abs(l1_coefs) > 1e-6,
    }).sort_values("abs_coef", ascending=False).reset_index(drop=True)
    l1_selected = l1_df.loc[l1_df["selected"], "feature"].tolist()
    l1_time = time.perf_counter() - t0

    no_internet_cols = [f for f in feature_names_std if "no internet service" in f]
    corr_set, chi2_set, rfe_set, l1_set = set(corr_selected), set(chi2_selected), set(rfe_selected), set(l1_selected)

    consensus_rows = []
    votes_map: dict[str, int] = {}
    for feat in feature_names_std:
        in_corr = feat in corr_set
        in_chi2 = feat in chi2_set
        in_rfe = feat in rfe_set
        in_l1 = feat in l1_set
        votes = int(in_corr) + int(in_chi2) + int(in_rfe) + int(in_l1)
        votes_map[feat] = votes
        consensus_rows.append({
            "feature": feat,
            "correlation": in_corr,
            "chi2": in_chi2,
            "rfe": in_rfe,
            "l1": in_l1,
            "vote_count": votes,
            "model_votes": int(in_chi2) + int(in_rfe) + int(in_l1),
        })
    consensus_df = (
        pd.DataFrame(consensus_rows)
        .sort_values(["vote_count", "model_votes", "feature"], ascending=[False, False, True])
        .reset_index(drop=True)
    )

    candidate_consensus = consensus_df.loc[consensus_df["vote_count"] >= 2, "feature"].tolist()
    cand_idx_before = [feature_names_std.index(f) for f in candidate_consensus]
    cond_before = float(np.linalg.cond(X_tr_std[:, cand_idx_before])) if cand_idx_before else 0.0

    final_selected, dropped_log, vif_table, cond_after = prune_multicollinearity(
        X_std=X_tr_std,
        all_names=feature_names_std,
        candidate_features=candidate_consensus,
        redundant_numeric_drop=redundant_numeric_drop,
        no_internet_cols=no_internet_cols,
        votes_map=votes_map,
        vif_threshold=vif_threshold,
    )

    return {
        "preprocess_std": preprocess_std,
        "preprocess_mm": preprocess_mm,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "X_tr_std": X_tr_std,
        "feature_names_std": feature_names_std,
        "corr_table": corr_table,
        "corr_selected": corr_selected,
        "collinear_pairs": collinear_pairs,
        "redundant_numeric_drop": redundant_numeric_drop,
        "redundant_no_internet_dummies": no_internet_cols,
        "chi2_table": chi2_df,
        "chi2_selected": chi2_selected,
        "rfe_table": rfe_df,
        "rfe_selected": rfe_selected,
        "l1_table": l1_df,
        "l1_selected": l1_selected,
        "consensus_table": consensus_df,
        "candidate_consensus_count": len(candidate_consensus),
        "condition_number_before_pruning": round(cond_before, 2),
        "condition_number_after_pruning": cond_after,
        "dropped_collinear_log": dropped_log,
        "vif_table": vif_table,
        "final_selected_features": final_selected,
        "timings": {
            "preprocessing": round(prep_time, 5),
            "correlation": round(corr_time, 5),
            "chi2": round(chi2_time, 5),
            "rfe": round(rfe_time, 5),
            "l1_logreg": round(l1_time, 5),
        },
    }


def run_feature_selection_pipeline(
    df_fe: pd.DataFrame,
    k_chi2: int = 15,
    n_rfe: int = 15,
    l1_c: float = 0.25,
    corr_threshold: float = 0.85,
    vif_threshold: float = 10.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run leakage-free feature selection, VIF pruning, nested CV, and out-of-fold validation."""
    df_work = df_fe.copy()
    if "SeniorCitizen" in df_work.columns:
        df_work["SeniorCitizen"] = df_work["SeniorCitizen"].astype(int).astype(str)

    drop_cols = [c for c in ["Churn", "Churn_Label", "churn_label", "Churn_Probability", "Predicted_Churn_Prob"] if c in df_work.columns]
    X = df_work.drop(columns=drop_cols)
    y = df_work["Churn"].astype(int)
    _assert_no_target_leakage(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    # Fit selection strictly on X_train
    train_sel = select_features_on_train(
        X_train, y_train,
        k_chi2=k_chi2, n_rfe=n_rfe, l1_c=l1_c,
        corr_threshold=corr_threshold, vif_threshold=vif_threshold,
        random_state=random_state,
    )
    preprocess_std = train_sel["preprocess_std"]
    feature_names_std = train_sel["feature_names_std"]
    X_train_std = train_sel["X_tr_std"]
    X_test_std = preprocess_std.transform(X_test)
    final_selected = train_sel["final_selected_features"]

    # Held-out test evaluation (Full 58 vs Selected non-collinear consensus)
    full_lr = _make_logistic_regression(l1=False, random_state=random_state)
    full_lr.fit(X_train_std, y_train)
    y_prob_full = full_lr.predict_proba(X_test_std)[:, 1]
    y_pred_full = (y_prob_full >= 0.5).astype(int)

    sel_indices = [feature_names_std.index(f) for f in final_selected]
    sel_lr = _make_logistic_regression(l1=False, random_state=random_state)
    sel_lr.fit(X_train_std[:, sel_indices], y_train)
    y_prob_sel = sel_lr.predict_proba(X_test_std[:, sel_indices])[:, 1]
    y_pred_sel = (y_prob_sel >= 0.5).astype(int)

    # True Nested 5-Fold CV on X_train (fit scaler + all 4 selectors + VIF inside EVERY fold!)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    nested_cv_aucs = []
    for tr_i, va_i in cv.split(X_train, y_train):
        fold_res = select_features_on_train(
            X_train.iloc[tr_i], y_train.iloc[tr_i],
            k_chi2=k_chi2, n_rfe=n_rfe, l1_c=l1_c,
            corr_threshold=corr_threshold, vif_threshold=vif_threshold,
            random_state=random_state,
        )
        f_names = fold_res["feature_names_std"]
        f_sel_idx = [f_names.index(f) for f in fold_res["final_selected_features"]]
        X_va_fold_std = fold_res["preprocess_std"].transform(X_train.iloc[va_i])
        fold_clf = _make_logistic_regression(l1=False, random_state=random_state)
        fold_clf.fit(fold_res["X_tr_std"][:, f_sel_idx], y_train.iloc[tr_i])
        va_prob = fold_clf.predict_proba(X_va_fold_std[:, f_sel_idx])[:, 1]
        nested_cv_aucs.append(float(roc_auc_score(y_train.iloc[va_i], va_prob)))

    # True Leakage-Free 5-Fold Out-Of-Fold (OOF) predictions across all 7,043 rows
    oof_probs = np.zeros(len(df_work), dtype=float)
    for tr_i, va_i in cv.split(X, y):
        fold_res = select_features_on_train(
            X.iloc[tr_i], y.iloc[tr_i],
            k_chi2=k_chi2, n_rfe=n_rfe, l1_c=l1_c,
            corr_threshold=corr_threshold, vif_threshold=vif_threshold,
            random_state=random_state,
        )
        f_names = fold_res["feature_names_std"]
        f_sel_idx = [f_names.index(f) for f in fold_res["final_selected_features"]]
        X_va_fold_std = fold_res["preprocess_std"].transform(X.iloc[va_i])
        fold_clf = _make_logistic_regression(l1=False, random_state=random_state)
        fold_clf.fit(fold_res["X_tr_std"][:, f_sel_idx], y.iloc[tr_i])
        oof_probs[va_i] = fold_clf.predict_proba(X_va_fold_std[:, f_sel_idx])[:, 1]

    oof_pred = (oof_probs >= 0.5).astype(int)
    model_validation = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "full_feature_count": int(X_train_std.shape[1]),
        "selected_feature_count": int(len(final_selected)),
        "condition_number_before_pruning": train_sel["condition_number_before_pruning"],
        "condition_number_after_pruning": train_sel["condition_number_after_pruning"],
        "max_vif_after_pruning": round(float(train_sel["vif_table"]["vif"].max()), 3),
        "full_model": {
            "roc_auc": round(float(roc_auc_score(y_test, y_prob_full)), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred_full)), 4),
            "precision": round(float(precision_score(y_test, y_pred_full)), 4),
            "recall": round(float(recall_score(y_test, y_pred_full)), 4),
            "f1": round(float(f1_score(y_test, y_pred_full)), 4),
        },
        "consensus_model": {
            "roc_auc": round(float(roc_auc_score(y_test, y_prob_sel)), 4),
            "cv5_roc_auc_mean": round(float(np.mean(nested_cv_aucs)), 4),
            "cv5_roc_auc_std": round(float(np.std(nested_cv_aucs)), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred_sel)), 4),
            "precision": round(float(precision_score(y_test, y_pred_sel)), 4),
            "recall": round(float(recall_score(y_test, y_pred_sel)), 4),
            "f1": round(float(f1_score(y_test, y_pred_sel)), 4),
        },
        "oof_nested_5fold": {
            "roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
            "accuracy": round(float(accuracy_score(y, oof_pred)), 4),
            "precision": round(float(precision_score(y, oof_pred)), 4),
            "recall": round(float(recall_score(y, oof_pred)), 4),
            "f1": round(float(f1_score(y, oof_pred)), 4),
            "brier_score": round(float(brier_score_loss(y, oof_probs)), 4),
        },
    }

    complexity_analysis = build_complexity_table(
        n_samples=int(X_train.shape[0]),
        p_raw=int(X_train.shape[1]),
        d_encoded=int(X_train_std.shape[1]),
        timings_sec=train_sel["timings"],
    )

    return {
        "split_shapes": {
            "X_train": X_train.shape,
            "X_test": X_test.shape,
            "X_train_encoded": X_train_std.shape,
            "X_test_encoded": X_test_std.shape,
        },
        "feature_names_encoded": feature_names_std,
        "correlation_table": train_sel["corr_table"],
        "correlation_selected": train_sel["corr_selected"],
        "collinear_pairs": train_sel["collinear_pairs"],
        "redundant_numeric_drop": train_sel["redundant_numeric_drop"],
        "redundant_no_internet_dummies": train_sel["redundant_no_internet_dummies"],
        "dropped_collinear_log": train_sel["dropped_collinear_log"],
        "vif_table": train_sel["vif_table"],
        "chi2_table": train_sel["chi2_table"],
        "chi2_selected": train_sel["chi2_selected"],
        "rfe_table": train_sel["rfe_table"],
        "rfe_selected": train_sel["rfe_selected"],
        "l1_table": train_sel["l1_table"],
        "l1_selected": train_sel["l1_selected"],
        "consensus_table": train_sel["consensus_table"],
        "final_selected_features": final_selected,
        "model_validation": model_validation,
        "oof_churn_probabilities": oof_probs,
        "complexity_analysis": complexity_analysis,
    }


def build_complexity_table(
    n_samples: int,
    p_raw: int,
    d_encoded: int,
    timings_sec: dict[str, float],
) -> pd.DataFrame:
    """Return theoretical time/space complexity and measured execution time."""
    rows = [
        {
            "Stage / Algorithm": "Feature Engineering (vectorized transforms)",
            "Time Complexity": "O(n * p)",
            "Space Complexity": "O(n * p)",
            "Actual Dimensions": f"n={n_samples}, p={p_raw}",
            "Measured Runtime (s)": timings_sec.get("preprocessing", 0.0),
            "Scalability Note": "Linear in rows and raw columns; scales easily to millions of rows.",
        },
        {
            "Stage / Algorithm": "Pearson Correlation Matrix (numeric subset)",
            "Time Complexity": "O(n * m^2)",
            "Space Complexity": "O(m^2)",
            "Actual Dimensions": "m=11 numeric features",
            "Measured Runtime (s)": timings_sec.get("correlation", 0.0),
            "Scalability Note": "Very fast for small m; quadratic in m if hundreds of numeric columns exist.",
        },
        {
            "Stage / Algorithm": "Chi-Square SelectKBest (Filter)",
            "Time Complexity": "O(n * d + d log d)",
            "Space Complexity": "O(n * d)",
            "Actual Dimensions": f"n={n_samples}, d={d_encoded}",
            "Measured Runtime (s)": timings_sec.get("chi2", 0.0),
            "Scalability Note": "Single pass over matrix; ideal for high-dimensional sparse OHE features.",
        },
        {
            "Stage / Algorithm": "RFE with Logistic Regression (Wrapper)",
            "Time Complexity": "O((d - k) * n * d * T)",
            "Space Complexity": "O(n * d)",
            "Actual Dimensions": f"d={d_encoded} -> k=15",
            "Measured Runtime (s)": timings_sec.get("rfe", 0.0),
            "Scalability Note": "Most expensive method; iteratively retrains estimator d-k times (T solver steps).",
        },
        {
            "Stage / Algorithm": "L1-Regularized Logistic Regression (Embedded)",
            "Time Complexity": "O(n * d * T)",
            "Space Complexity": "O(n * d)",
            "Actual Dimensions": f"n={n_samples}, d={d_encoded}",
            "Measured Runtime (s)": timings_sec.get("l1_logreg", 0.0),
            "Scalability Note": "Single coordinate-descent optimization; induces sparsity automatically.",
        },
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.preprocessing import preprocess_telco_data
    from src.feature_engineering import engineer_features

    clean_df, _ = preprocess_telco_data(output_path=None)
    fe_df = engineer_features(clean_df)
    res = run_feature_selection_pipeline(fe_df)
    print("Final selected:", len(res["final_selected_features"]), res["final_selected_features"])
    print("Dropped collinear:", res["dropped_collinear_log"])
    print("Max VIF:", res["vif_table"]["vif"].max(), "| Cond:", res["model_validation"]["condition_number_after_pruning"])
    print("Model validation:", res["model_validation"])
