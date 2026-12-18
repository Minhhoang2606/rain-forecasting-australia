"""Tune five model families on Stage 4 features and evaluate calibration on 2016 Validation.

Compares Logistic Regression, HistGradientBoosting, LightGBM, XGBoost, and CatBoost
fit strictly on Train (<= 2015), evaluates out-of-fold Platt/Isotonic calibration
and class-weighting trade-offs on 2016 Validation, and saves winning configs for Test.
"""

import json
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_prep import chronological_split, load_and_clean_core
from src.features import (
    LinearInteractionEncoder,
    StationMedianImputer,
    add_gap_safe_lags,
    add_intraday_and_seasonality,
    add_linear_hurdle_transforms,
    add_spatial_neighbor_features,
    add_wind_vectors,
)
from src.metrics import compute_classification_metrics, find_best_threshold

FIG_DIR = ROOT_DIR / "figures"
RES_DIR = ROOT_DIR / "results"
DPI = 180

RAW_NUM = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm",
    "Cloud9am_is_obscured", "Cloud3pm_is_obscured",
]
RAW_CAT = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]
WIND_VEC_COLS = [
    "WindGustDir_sin", "WindGustDir_cos", "WindGustDir_u", "WindGustDir_v",
    "WindDir9am_sin", "WindDir9am_cos", "WindDir9am_u", "WindDir9am_v",
    "WindDir3pm_sin", "WindDir3pm_cos", "WindDir3pm_u", "WindDir3pm_v",
]
INTRADAY_SEASON_NUM = [
    "PressureDiff", "HumidityDiff", "TempDiff", "TempRange",
    "WindSpeedDiff", "CloudDiff", "DewPointProxy3pm",
    "doy_sin", "doy_cos",
]
LAG_NUM = [
    "Pressure3pm_lag1", "Pressure3pm_lag2", "Pressure3pm_delta1d",
    "Humidity3pm_lag1", "Humidity3pm_delta1d",
    "Rainfall_lag1", "Rainfall_lag2", "Sunshine_lag1",
    "MaxTemp_lag1", "WindGustSpeed_lag1",
    "Rainfall_roll3d_sum", "Humidity3pm_roll3d_mean", "Pressure3pm_roll3d_mean",
]
SPATIAL_NUM = [
    "Latitude", "Longitude",
    "nbr_Humidity3pm", "nbr_Pressure3pm", "nbr_PressureDiff",
    "nbr_Rainfall", "nbr_Sunshine", "nbr_RainToday_rate",
]


def build_stage4_dataset() -> pd.DataFrame:
    """Load core cleaned records and build all Stage 4 causal features."""
    df = load_and_clean_core(ROOT_DIR / "weatherAUS.csv")
    df["n_missing_raw"] = df[RAW_NUM + RAW_CAT].isna().sum(axis=1).astype("int8")
    df = add_wind_vectors(df)
    df = add_intraday_and_seasonality(df)
    df = add_gap_safe_lags(df)
    df = add_spatial_neighbor_features(df, k_neighbors=3)
    df = add_linear_hurdle_transforms(df)
    return df


def build_stage4_logreg_pipeline(c_val: float = 1.0, class_weight: str | None = None) -> Pipeline:
    """Build Stage 4 linear preprocessing + regularized Logistic Regression pipeline."""
    num_cols = (
        [c for c in RAW_NUM if c not in ("Rainfall", "Evaporation")]
        + ["Rainfall_log1p", "Evaporation_log1p", "HasAnyRain"]
        + WIND_VEC_COLS
        + INTRADAY_SEASON_NUM
        + [c for c in LAG_NUM if c not in ("Rainfall_lag1", "Rainfall_lag2", "Rainfall_roll3d_sum")]
        + ["Rainfall_lag1_log1p", "Rainfall_lag2_log1p", "Rainfall_roll3d_log1p"]
        + SPATIAL_NUM
    )
    num_cols_needed = list(dict.fromkeys(num_cols + ["Month"]))
    num_pipe = Pipeline([
        ("imp", StationMedianImputer(num_cols=num_cols, use_month=True, min_miss_for_flag=0.01)),
        ("sc", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    inter_cols = ["Location", "doy_sin", "doy_cos", "WindDir3pm_u", "WindDir3pm_v"]

    prep = ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(dict.fromkeys(["Location"] + num_cols_needed))),
            ("cat", cat_pipe, ["Location", "RainToday"]),
            ("inter", LinearInteractionEncoder(include_season=True, include_wind=True), inter_cols),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(C=c_val, class_weight=class_weight, max_iter=1000, random_state=42)),
    ])


def get_tree_columns(include_wind_vecs: bool) -> tuple[list[str], list[str]]:
    """Return Stage 4 numeric+categorical feature list for tree models."""
    num_cols = list(RAW_NUM) + ["n_missing_raw"]
    if include_wind_vecs:
        num_cols += WIND_VEC_COLS
    num_cols += INTRADAY_SEASON_NUM + ["Month"] + LAG_NUM + SPATIAL_NUM
    feat_cols = list(dict.fromkeys(num_cols + RAW_CAT))
    return feat_cols, list(RAW_CAT)


def prepare_tree_frames(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feat_cols: list[str],
    cat_cols: list[str],
    fill_cat_str: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare tree DataFrames with Train-frozen categories (or 'Missing' strings for CatBoost)."""
    X_tr = train_df[feat_cols].copy()
    X_va = val_df[feat_cols].copy()
    if fill_cat_str:
        for col in cat_cols:
            X_tr[col] = X_tr[col].fillna("Missing").astype(str)
            X_va[col] = X_va[col].fillna("Missing").astype(str)
    else:
        for col in cat_cols:
            cats = pd.Index(sorted(X_tr[col].dropna().unique()))
            X_tr[col] = pd.Categorical(X_tr[col], categories=cats)
            X_va[col] = pd.Categorical(X_va[col], categories=cats)
    return X_tr, X_va


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across quantile probability bins."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(y_prob, quantiles)
    edges[0], edges[-1] = -1e-9, 1.0 + 1e-9
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob > edges[i]) & (y_prob <= edges[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def oof_calibrate_probs(y_true: np.ndarray, y_prob: np.ndarray, method: str) -> np.ndarray:
    """Run 5-fold out-of-fold Platt or Isotonic calibration on validation probabilities."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros_like(y_prob, dtype=float)
    p_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))[:, None]

    for tr_idx, te_idx in skf.split(logits, y_true):
        if method == "platt":
            cal = LogisticRegression(C=1e6, solver="lbfgs")
            cal.fit(logits[tr_idx], y_true[tr_idx])
            oof[te_idx] = cal.predict_proba(logits[te_idx])[:, 1]
        elif method == "isotonic":
            cal = IsotonicRegression(out_of_bounds="clip")
            cal.fit(y_prob[tr_idx], y_true[tr_idx])
            oof[te_idx] = cal.predict(y_prob[te_idx])
    return oof


def record_row(name: str, family: str, params_str: str, y_val: np.ndarray, prob: np.ndarray) -> dict:
    """Compute validation metrics at default 0.50 and F1-tuned thresholds plus ECE."""
    t_best, _ = find_best_threshold(y_val, prob, metric="f1")
    m05 = compute_classification_metrics(y_val, prob, threshold=0.50)
    mt = compute_classification_metrics(y_val, prob, threshold=t_best)
    return {
        "model": name,
        "family": family,
        "params": params_str,
        "pr_auc": m05["pr_auc"],
        "roc_auc": m05["roc_auc"],
        "log_loss": m05["log_loss"],
        "brier_score": m05["brier_score"],
        "ece_10": compute_ece(y_val, prob, n_bins=10),
        "f1_05": m05["f1"],
        "best_thresh": t_best,
        "f1_tuned": mt["f1"],
        "mcc_tuned": mt["mcc"],
    }


def plot_model_selection_and_calibration(
    best_df: pd.DataFrame,
    y_val: np.ndarray,
    cal_curves: dict[str, tuple[np.ndarray, str]],
    out_path: Path,
) -> None:
    """Plot 1x2 tuned model PR-AUC ranking and calibration reliability curves."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6))

    # Panel A: Tuned model comparison by PR-AUC (with ROC-AUC & Log-Loss annotated)
    ax = axes[0]
    plot_df = best_df.sort_values("pr_auc", ascending=True)
    bar_colors = ["#2b6cb0" if "LogReg" in m else "#2f855a" for m in plot_df["model"]]
    bars = ax.barh(plot_df["model"], plot_df["pr_auc"], color=bar_colors, height=0.62, alpha=0.9)
    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        ax.text(
            row["pr_auc"] + 0.0015,
            bar.get_y() + bar.get_height() / 2,
            f"{row['pr_auc']:.4f}  (ROC {row['roc_auc']:.4f}, Loss {row['log_loss']:.4f})",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color="#1a202c",
        )
    min_pr = plot_df["pr_auc"].min()
    max_pr = plot_df["pr_auc"].max()
    ax.set_xlim(min_pr - 0.025, max_pr + 0.055)
    ax.set_title("A. Tuned Model Families on 2016 Validation (PR-AUC)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("PR-AUC (Higher = Better)")

    # Panel B: Reliability curves comparing unweighted vs calibrated vs class-weighted
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color="#718096", linestyle="--", lw=1.3, label="Perfectly Calibrated")
    for label, (prob, style_color) in cal_curves.items():
        frac_pos, mean_pred = calibration_curve(y_val, prob, n_bins=10, strategy="quantile")
        brier = compute_classification_metrics(y_val, prob)["brier_score"]
        ax.plot(mean_pred, frac_pos, "-o", lw=2.0, ms=5.0, color=style_color,
                label=f"{label} (Brier={brier:.4f})")

    ax.set_title("B. Calibration & Class-Weighting Trade-Off (10 Quantile Bins)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Rain Frequency")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Section 6 Model Selection, Hyperparameter Tuning & Probability Calibration (2016 Val)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run Section 6 feature pruning check, 5-family tuning, and OOF calibration analysis."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    df = build_stage4_dataset()
    train_df, val_df, _ = chronological_split(df)
    y_train = train_df["target"].to_numpy()
    y_val = val_df["target"].to_numpy()
    scale_pos = float((y_train == 0).sum() / (y_train == 1).sum())

    # 1. Tree feature check: Stage 4 with vs. without Stage 1 redundant wind vector columns
    cols_67, cat_cols = get_tree_columns(include_wind_vecs=True)
    cols_55, _ = get_tree_columns(include_wind_vecs=False)
    for tag, fcols in (("67 feats (with wind vecs)", cols_67), ("55 feats (pruned wind vecs)", cols_55)):
        X_tr, X_va = prepare_tree_frames(train_df, val_df, fcols, cat_cols)
        m_chk = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42)
        m_chk.fit(X_tr, y_train)
        p_chk = m_chk.predict_proba(X_va)[:, 1]
        met = compute_classification_metrics(y_val, p_chk)
        print(f"HGB default [{tag}]: PR-AUC={met['pr_auc']:.4f}, ROC-AUC={met['roc_auc']:.4f}, LogLoss={met['log_loss']:.4f}")

    # Pick winning tree feature set automatically based on validation PR-AUC
    X_tr67, X_va67 = prepare_tree_frames(train_df, val_df, cols_67, cat_cols)
    X_tr55, X_va55 = prepare_tree_frames(train_df, val_df, cols_55, cat_cols)
    p67 = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42).fit(X_tr67, y_train).predict_proba(X_va67)[:, 1]
    p55 = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42).fit(X_tr55, y_train).predict_proba(X_va55)[:, 1]
    use_wind_vecs = compute_classification_metrics(y_val, p67)["pr_auc"] >= compute_classification_metrics(y_val, p55)["pr_auc"]
    tree_cols = cols_67 if use_wind_vecs else cols_55
    print(f"Selected tree feature set: {len(tree_cols)} features (include_wind_vecs={use_wind_vecs})")

    X_tr_tree, X_va_tree = prepare_tree_frames(train_df, val_df, tree_cols, cat_cols, fill_cat_str=False)
    X_tr_cb, X_va_cb = prepare_tree_frames(train_df, val_df, tree_cols, cat_cols, fill_cat_str=True)

    all_records = []
    best_models = {}

    # 2. Tune Logistic Regression (C sweep)
    best_lr = (-1.0, None, None, None)
    for c_val in (0.01, 0.05, 0.1, 0.3, 1.0, 3.0):
        pipe = build_stage4_logreg_pipeline(c_val=c_val)
        pipe.fit(train_df, y_train)
        prob = pipe.predict_proba(val_df)[:, 1]
        rec = record_row(f"LogReg (C={c_val})", "LogisticRegression", f"C={c_val}", y_val, prob)
        all_records.append(rec)
        if rec["pr_auc"] > best_lr[0]:
            best_lr = (rec["pr_auc"], c_val, prob, rec)

    # Balanced class_weight check on Logistic Regression at best C
    lr_bal = build_stage4_logreg_pipeline(c_val=best_lr[1], class_weight="balanced")
    lr_bal.fit(train_df, y_train)
    p_lr_bal = lr_bal.predict_proba(val_df)[:, 1]
    all_records.append(record_row(
        f"LogReg Balanced (C={best_lr[1]})", "LogisticRegression-Balanced",
        f"C={best_lr[1]}, class_weight=balanced", y_val, p_lr_bal,
    ))
    best_models["Logistic Regression (Stage 4)"] = (best_lr[3], {"C": best_lr[1]}, best_lr[2])

    # 3. Tune HistGradientBoostingClassifier
    hgb_grid = [
        {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 40, "l2_regularization": 1.0},
        {"learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 50, "l2_regularization": 2.0},
        {"learning_rate": 0.03, "max_leaf_nodes": 63, "min_samples_leaf": 50, "l2_regularization": 2.0},
        {"learning_rate": 0.03, "max_leaf_nodes": 127, "min_samples_leaf": 80, "l2_regularization": 5.0},
        {"learning_rate": 0.05, "max_leaf_nodes": 127, "min_samples_leaf": 80, "l2_regularization": 5.0},
    ]
    best_hgb = (-1.0, None, None, None)
    for params in hgb_grid:
        clf = HistGradientBoostingClassifier(
            max_iter=500, early_stopping=True, n_iter_no_change=25,
            categorical_features="from_dtype", random_state=42, **params,
        )
        clf.fit(X_tr_tree, y_train)
        prob = clf.predict_proba(X_va_tree)[:, 1]
        pstr = ", ".join(f"{k}={v}" for k, v in params.items())
        rec = record_row("HistGradientBoosting", "HistGradientBoosting", pstr, y_val, prob)
        all_records.append(rec)
        if rec["pr_auc"] > best_hgb[0]:
            best_hgb = (rec["pr_auc"], {**params, "n_iter_": int(clf.n_iter_)}, prob, rec)
    best_models["HistGradientBoosting"] = (best_hgb[3], best_hgb[1], best_hgb[2])

    # 4. Tune LightGBM
    lgb_grid = [
        {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 50, "colsample_bytree": 0.8, "reg_lambda": 2.0},
        {"learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 60, "colsample_bytree": 0.75, "reg_lambda": 5.0},
        {"learning_rate": 0.03, "num_leaves": 127, "min_child_samples": 80, "colsample_bytree": 0.7, "reg_lambda": 5.0},
        {"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 60, "colsample_bytree": 0.8, "reg_lambda": 2.0},
        {"learning_rate": 0.03, "num_leaves": 95, "min_child_samples": 100, "colsample_bytree": 0.7, "reg_lambda": 10.0},
    ]
    best_lgb = (-1.0, None, None, None)
    for params in lgb_grid:
        clf = LGBMClassifier(
            n_estimators=2000, subsample=0.8, subsample_freq=1,
            random_state=42, n_jobs=-1, verbose=-1, **params,
        )
        clf.fit(
            X_tr_tree, y_train,
            eval_set=[(X_va_tree, y_val)],
            callbacks=[early_stopping(50, verbose=False)],
        )
        prob = clf.predict_proba(X_va_tree)[:, 1]
        best_n = int(clf.best_iteration_ or clf.n_estimators)
        pstr = f"n_est={best_n}, " + ", ".join(f"{k}={v}" for k, v in params.items())
        rec = record_row("LightGBM", "LightGBM", pstr, y_val, prob)
        all_records.append(rec)
        if rec["pr_auc"] > best_lgb[0]:
            best_lgb = (rec["pr_auc"], {**params, "best_iteration": best_n}, prob, rec)
    best_models["LightGBM"] = (best_lgb[3], best_lgb[1], best_lgb[2])

    # 5. Tune XGBoost
    xgb_grid = [
        {"learning_rate": 0.03, "max_depth": 5, "min_child_weight": 20, "colsample_bytree": 0.8, "reg_lambda": 5.0},
        {"learning_rate": 0.03, "max_depth": 6, "min_child_weight": 30, "colsample_bytree": 0.75, "reg_lambda": 5.0},
        {"learning_rate": 0.03, "max_depth": 7, "min_child_weight": 50, "colsample_bytree": 0.7, "reg_lambda": 10.0},
        {"learning_rate": 0.05, "max_depth": 6, "min_child_weight": 30, "colsample_bytree": 0.8, "reg_lambda": 5.0},
    ]
    best_xgb = (-1.0, None, None, None)
    for params in xgb_grid:
        clf = XGBClassifier(
            n_estimators=2000, subsample=0.8, tree_method="hist",
            enable_categorical=True, eval_metric="logloss", early_stopping_rounds=50,
            random_state=42, n_jobs=-1, **params,
        )
        clf.fit(X_tr_tree, y_train, eval_set=[(X_va_tree, y_val)], verbose=False)
        prob = clf.predict_proba(X_va_tree)[:, 1]
        best_n = int(clf.best_iteration + 1)
        pstr = f"n_est={best_n}, " + ", ".join(f"{k}={v}" for k, v in params.items())
        rec = record_row("XGBoost", "XGBoost", pstr, y_val, prob)
        all_records.append(rec)
        if rec["pr_auc"] > best_xgb[0]:
            best_xgb = (rec["pr_auc"], {**params, "best_iteration": best_n}, prob, rec)
    best_models["XGBoost"] = (best_xgb[3], best_xgb[1], best_xgb[2])

    # 6. Tune CatBoost
    cb_grid = [
        {"depth": 6, "l2_leaf_reg": 3.0, "learning_rate": 0.05},
        {"depth": 6, "l2_leaf_reg": 10.0, "learning_rate": 0.05},
        {"depth": 8, "l2_leaf_reg": 5.0, "learning_rate": 0.04},
        {"depth": 8, "l2_leaf_reg": 12.0, "learning_rate": 0.04},
    ]
    best_cb = (-1.0, None, None, None)
    for params in cb_grid:
        clf = CatBoostClassifier(
            iterations=2000, eval_metric="Logloss", early_stopping_rounds=60,
            cat_features=cat_cols, random_seed=42, verbose=0, allow_writing_files=False, **params,
        )
        clf.fit(X_tr_cb, y_train, eval_set=(X_va_cb, y_val))
        prob = clf.predict_proba(X_va_cb)[:, 1]
        best_n = int(clf.get_best_iteration() + 1)
        pstr = f"iters={best_n}, " + ", ".join(f"{k}={v}" for k, v in params.items())
        rec = record_row("CatBoost", "CatBoost", pstr, y_val, prob)
        all_records.append(rec)
        if rec["pr_auc"] > best_cb[0]:
            best_cb = (rec["pr_auc"], {**params, "best_iteration": best_n}, prob, rec)
    best_models["CatBoost"] = (best_cb[3], best_cb[1], best_cb[2])

    # Identify overall top GBDT by validation PR-AUC
    tree_names = ("HistGradientBoosting", "LightGBM", "XGBoost", "CatBoost")
    top_tree_name = max(tree_names, key=lambda n: best_models[n][0]["pr_auc"])
    top_rec, top_params, top_prob = best_models[top_tree_name]

    # 7. Scale_pos_weight check on the winning GBDT family
    if top_tree_name == "LightGBM":
        spw_params = {k: v for k, v in top_params.items() if k != "best_iteration"}
        spw_clf = LGBMClassifier(
            n_estimators=2000, subsample=0.8, subsample_freq=1,
            scale_pos_weight=scale_pos, random_state=42, n_jobs=-1, verbose=-1, **spw_params,
        )
        spw_clf.fit(X_tr_tree, y_train, eval_set=[(X_va_tree, y_val)], callbacks=[early_stopping(50, verbose=False)])
        p_tree_bal = spw_clf.predict_proba(X_va_tree)[:, 1]
    elif top_tree_name == "XGBoost":
        spw_params = {k: v for k, v in top_params.items() if k != "best_iteration"}
        spw_clf = XGBClassifier(
            n_estimators=2000, subsample=0.8, tree_method="hist", enable_categorical=True,
            eval_metric="logloss", early_stopping_rounds=50, scale_pos_weight=scale_pos,
            random_state=42, n_jobs=-1, **spw_params,
        )
        spw_clf.fit(X_tr_tree, y_train, eval_set=[(X_va_tree, y_val)], verbose=False)
        p_tree_bal = spw_clf.predict_proba(X_va_tree)[:, 1]
    elif top_tree_name == "CatBoost":
        spw_params = {k: v for k, v in top_params.items() if k != "best_iteration"}
        spw_clf = CatBoostClassifier(
            iterations=2000, eval_metric="Logloss", early_stopping_rounds=60,
            cat_features=cat_cols, scale_pos_weight=scale_pos, random_seed=42, verbose=0,
            allow_writing_files=False, **spw_params,
        )
        spw_clf.fit(X_tr_cb, y_train, eval_set=(X_va_cb, y_val))
        p_tree_bal = spw_clf.predict_proba(X_va_cb)[:, 1]
    else:
        spw_params = {k: v for k, v in top_params.items() if k != "n_iter_"}
        spw_clf = HistGradientBoostingClassifier(
            max_iter=500, early_stopping=True, n_iter_no_change=25,
            categorical_features="from_dtype", class_weight="balanced", random_state=42, **spw_params,
        )
        spw_clf.fit(X_tr_tree, y_train)
        p_tree_bal = spw_clf.predict_proba(X_va_tree)[:, 1]

    all_records.append(record_row(
        f"{top_tree_name} (Balanced spw={scale_pos:.2f})", f"{top_tree_name}-Balanced",
        f"scale_pos_weight={scale_pos:.2f}", y_val, p_tree_bal,
    ))

    # 8. Out-of-fold calibration comparison on winning GBDT
    p_platt_oof = oof_calibrate_probs(y_val, top_prob, "platt")
    p_iso_oof = oof_calibrate_probs(y_val, top_prob, "isotonic")
    all_records.append(record_row(f"{top_tree_name} + OOF Platt", f"{top_tree_name}-Platt", "5-fold OOF Platt", y_val, p_platt_oof))
    all_records.append(record_row(f"{top_tree_name} + OOF Isotonic", f"{top_tree_name}-Isotonic", "5-fold OOF Isotonic", y_val, p_iso_oof))

    res_df = pd.DataFrame(all_records)
    res_df.to_csv(RES_DIR / "section6_model_selection_val2016.csv", index=False)

    # Best-per-family summary table
    summary_rows = []
    for label in ("Logistic Regression (Stage 4)", "HistGradientBoosting", "LightGBM", "XGBoost", "CatBoost"):
        r, _, _ = best_models[label]
        summary_rows.append({**r, "model": label})
    best_family_df = pd.DataFrame(summary_rows)

    print("\n=== Section 6: Best Model per Family (2016 Validation) ===")
    cols_show = ["model", "pr_auc", "roc_auc", "log_loss", "brier_score", "ece_10", "best_thresh", "f1_tuned", "mcc_tuned", "params"]
    print(best_family_df[cols_show].round(4).to_string(index=False))

    print("\n=== Calibration & Class-Weighting Check ===")
    cal_rows = [
        {**top_rec, "model": f"{top_tree_name} (Unweighted Raw)"},
        all_records[-2],
        all_records[-1],
        all_records[-3],
        all_records[6],  # LogReg Balanced
    ]
    print(pd.DataFrame(cal_rows)[cols_show[:-1]].round(4).to_string(index=False))

    # Plot Section 6 figure
    cal_curves = {
        f"{top_tree_name} (Unweighted)": (top_prob, "#2f855a"),
        f"{top_tree_name} (OOF Platt)": (p_platt_oof, "#dd6b20"),
        "LogReg Stage 4 (Unweighted)": (best_models["Logistic Regression (Stage 4)"][2], "#2b6cb0"),
        f"{top_tree_name} (Balanced spw)": (p_tree_bal, "#c53030"),
    }
    plot_model_selection_and_calibration(
        best_family_df, y_val, cal_curves, FIG_DIR / "fig6_1_model_selection_calibration.png"
    )

    # Persist winning configs for Section 7 Test evaluation
    best_cal_method = "none"
    if compute_classification_metrics(y_val, p_platt_oof)["log_loss"] + 1e-4 < top_rec["log_loss"]:
        best_cal_method = "platt"
    elif compute_classification_metrics(y_val, p_iso_oof)["log_loss"] + 1e-4 < top_rec["log_loss"]:
        best_cal_method = "isotonic"

    configs = {
        "include_wind_vecs_for_trees": use_wind_vecs,
        "top_tree_family": top_tree_name,
        "calibration_method": best_cal_method,
        "best_models": {
            k: {"params": v[1], "best_thresh": float(v[0]["best_thresh"]), "val_pr_auc": float(v[0]["pr_auc"])}
            for k, v in best_models.items()
        },
    }
    (RES_DIR / "section6_best_configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    print(f"\nSaved section6_model_selection_val2016.csv, section6_best_configs.json, and fig6_1_model_selection_calibration.png.")


if __name__ == "__main__":
    main()
