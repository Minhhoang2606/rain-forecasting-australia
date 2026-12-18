"""Run controlled 5-stage feature engineering ablation on 2016 Validation.

Compares Logistic Regression and default HistGradientBoostingClassifier across
identical chronological splits (Train <= 2015, Val 2016; 2017 Test untouched).
"""

from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
from src.metrics import compute_classification_metrics, evaluate_by_group, find_best_threshold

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


def evaluate_logreg_stage(
    stage_idx: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, int]:
    """Build and evaluate the Logistic Regression pipeline corresponding to ablation stage_idx."""
    if stage_idx == 0:
        prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), RAW_NUM),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), RAW_CAT),
        ])
        pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
        cols = RAW_NUM + RAW_CAT
        pipe.fit(train_df[cols], y_train)
        prob = pipe.predict_proba(val_df[cols])[:, 1]
        n_feat = pipe.named_steps["clf"].coef_.shape[1]
    else:
        # Replace raw Rainfall/Evaporation with log1p + HasAnyRain hurdle in linear Stages 1-4
        num_cols = [c for c in RAW_NUM if c not in ("Rainfall", "Evaporation")] + [
            "Rainfall_log1p", "Evaporation_log1p", "HasAnyRain"
        ] + WIND_VEC_COLS
        cat_cols = ["Location", "RainToday"]

        if stage_idx >= 2:
            num_cols += INTRADAY_SEASON_NUM
        if stage_idx >= 3:
            lag_linear = [c for c in LAG_NUM if c not in ("Rainfall_lag1", "Rainfall_lag2", "Rainfall_roll3d_sum")]
            num_cols += lag_linear + ["Rainfall_lag1_log1p", "Rainfall_lag2_log1p", "Rainfall_roll3d_log1p"]
        if stage_idx >= 4:
            num_cols += SPATIAL_NUM

        use_month = stage_idx >= 2
        num_cols_needed = list(dict.fromkeys(num_cols + (["Month"] if use_month else [])))
        num_pipe = Pipeline([
            ("imp", StationMedianImputer(num_cols=num_cols, use_month=use_month, min_miss_for_flag=0.01)),
            ("sc", StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        transformers = [
            ("num", num_pipe, list(dict.fromkeys(["Location"] + num_cols_needed))),
            ("cat", cat_pipe, cat_cols),
        ]
        if stage_idx >= 2:
            inter_cols = ["Location", "doy_sin", "doy_cos", "WindDir3pm_u", "WindDir3pm_v"]
            transformers.append((
                "inter",
                LinearInteractionEncoder(include_season=True, include_wind=True),
                inter_cols,
            ))

        prep = ColumnTransformer(transformers=transformers, remainder="drop")
        pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
        pipe.fit(train_df, y_train)
        prob = pipe.predict_proba(val_df)[:, 1]
        n_feat = pipe.named_steps["clf"].coef_.shape[1]

    t_best, _ = find_best_threshold(y_val, prob, metric="f1")
    m05 = compute_classification_metrics(y_val, prob, threshold=0.50)
    mt = compute_classification_metrics(y_val, prob, threshold=t_best)
    return {
        "n_features": n_feat,
        "pr_auc": m05["pr_auc"],
        "roc_auc": m05["roc_auc"],
        "log_loss": m05["log_loss"],
        "brier_score": m05["brier_score"],
        "f1_05": m05["f1"],
        "best_thresh": t_best,
        "f1_tuned": mt["f1"],
        "mcc_tuned": mt["mcc"],
    }, prob, n_feat


def evaluate_hgb_stage(
    stage_idx: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, int]:
    """Train and evaluate default HistGradientBoostingClassifier at ablation stage_idx."""
    num_cols = list(RAW_NUM)
    cat_cols = list(RAW_CAT)

    if stage_idx >= 1:
        num_cols += ["n_missing_raw"] + WIND_VEC_COLS
    if stage_idx >= 2:
        num_cols += INTRADAY_SEASON_NUM + ["Month"]
    if stage_idx >= 3:
        num_cols += LAG_NUM
    if stage_idx >= 4:
        num_cols += SPATIAL_NUM

    feat_cols = list(dict.fromkeys(num_cols + cat_cols))
    X_tr = train_df[feat_cols].copy()
    X_va = val_df[feat_cols].copy()

    # Freeze categorical levels from Train so unseen Val labels map safely to NaN
    for col in cat_cols:
        cats = pd.Index(sorted(X_tr[col].dropna().unique()))
        X_tr[col] = pd.Categorical(X_tr[col], categories=cats)
        X_va[col] = pd.Categorical(X_va[col], categories=cats)

    clf = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42)
    clf.fit(X_tr, y_train)
    prob = clf.predict_proba(X_va)[:, 1]

    t_best, _ = find_best_threshold(y_val, prob, metric="f1")
    m05 = compute_classification_metrics(y_val, prob, threshold=0.50)
    mt = compute_classification_metrics(y_val, prob, threshold=t_best)
    return {
        "n_features": len(feat_cols),
        "pr_auc": m05["pr_auc"],
        "roc_auc": m05["roc_auc"],
        "log_loss": m05["log_loss"],
        "brier_score": m05["brier_score"],
        "f1_05": m05["f1"],
        "best_thresh": t_best,
        "f1_tuned": mt["f1"],
        "mcc_tuned": mt["mcc"],
    }, prob, len(feat_cols)


def plot_ablation(res_df: pd.DataFrame, out_path: Path) -> None:
    """Plot PR-AUC and Log-Loss progression across ablation stages 0..4."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    styles = {
        "Logistic Regression": ("#2b6cb0", "-o"),
        "HistGradientBoosting": ("#2f855a", "-s"),
    }
    short_labels = [
        "S0\nRaw",
        "S1\nModel Prep",
        "S2\nDeltas+Season",
        "S3\nLags+Roll3D",
        "S4\nSpatial Nbrs",
    ]

    for ax, metric, title, ylabel, higher_better in [
        (axes[0], "pr_auc", "A. PR-AUC Across Feature Stages (Higher = Better)", "PR-AUC (2016 Val)", True),
        (axes[1], "log_loss", "B. Log-Loss Across Feature Stages (Lower = Better)", "Log-Loss (2016 Val)", False),
    ]:
        for model_name, (color, marker) in styles.items():
            sub = res_df[res_df["model"] == model_name].sort_values("stage_idx")
            x = sub["stage_idx"].to_numpy()
            y = sub[metric].to_numpy()
            ax.plot(x, y, marker, color=color, lw=2.3, ms=7, label=model_name)

            is_top = (model_name == "HistGradientBoosting") if higher_better else (model_name == "Logistic Regression")
            y_off = 0.0028 if is_top else -0.0038
            va = "bottom" if is_top else "top"
            for xi, yi in zip(x, y):
                ax.text(xi, yi + y_off, f"{yi:.4f}", ha="center", va=va, fontsize=8.3,
                        fontweight="bold", color=color)

        ax.set_xticks(range(5))
        ax.set_xticklabels(short_labels, fontsize=9.2)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10.5)
        y_min, y_max = ax.get_ylim()
        span = y_max - y_min
        ax.set_ylim(y_min - 0.14 * span, y_max + 0.14 * span)
        ax.legend(loc="best", fontsize=9, frameon=True)

    fig.suptitle(
        "Section 5 Controlled Feature Engineering Ablation on 2016 Validation (n = 17,508)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Build causal features, run 5-stage ablation on 2016 Val, and export results/figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_core(ROOT_DIR / "weatherAUS.csv")
    df["n_missing_raw"] = df[RAW_NUM + RAW_CAT].isna().sum(axis=1).astype("int8")

    # Apply causal domain feature builders on the sorted station-date table
    df = add_wind_vectors(df)
    df = add_intraday_and_seasonality(df)
    df = add_gap_safe_lags(df)
    df = add_spatial_neighbor_features(df, k_neighbors=3)
    df = add_linear_hurdle_transforms(df)

    train_df, val_df, _ = chronological_split(df)
    y_train = train_df["target"].to_numpy()
    y_val = val_df["target"].to_numpy()

    stage_names = {
        0: "Stage 0: Raw Cleaned (Sec 4)",
        1: "Stage 1: + Model-Specific Prep",
        2: "Stage 2: + Intra-day Deltas & Season",
        3: "Stage 3: + Gap-Safe Lags & Roll3D",
        4: "Stage 4: + Spatial Neighbors",
    }

    records = []
    probs_cache = {}
    for s_idx, s_label in stage_names.items():
        lr_metrics, lr_prob, _ = evaluate_logreg_stage(s_idx, train_df, val_df, y_train, y_val)
        hgb_metrics, hgb_prob, _ = evaluate_hgb_stage(s_idx, train_df, val_df, y_train, y_val)

        records.append({"stage_idx": s_idx, "stage": s_label, "model": "Logistic Regression", **lr_metrics})
        records.append({"stage_idx": s_idx, "stage": s_label, "model": "HistGradientBoosting", **hgb_metrics})
        probs_cache[(s_idx, "Logistic Regression")] = (lr_prob, lr_metrics["best_thresh"])
        probs_cache[(s_idx, "HistGradientBoosting")] = (hgb_prob, hgb_metrics["best_thresh"])

    res_df = pd.DataFrame(records)
    res_df.to_csv(RES_DIR / "section5_ablation_val2016.csv", index=False)

    print("=== Section 5: Controlled Ablation on 2016 Validation ===")
    cols_show = ["stage", "model", "n_features", "pr_auc", "roc_auc", "log_loss", "brier_score", "best_thresh", "f1_tuned", "mcc_tuned"]
    print(res_df[cols_show].round(4).to_string(index=False))

    plot_ablation(res_df, FIG_DIR / "fig5_1_feature_ablation.png")

    # Compare regional performance at Stage 4 vs Stage 0
    print("\n=== Stage 4 Regional Breakdown (2016 Val) ===")
    for model_name in ("Logistic Regression", "HistGradientBoosting"):
        prob, th = probs_cache[(4, model_name)]
        print(f"--- {model_name} Stage 4 (@{th:.3f}) ---")
        print(evaluate_by_group(val_df, y_val, prob, "ClimateZone", threshold=th).to_string(index=False))


if __name__ == "__main__":
    main()
