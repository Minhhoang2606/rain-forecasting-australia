"""Train and evaluate Section 4 raw-feature baselines on 2016 Validation.

Compares Dummy Majority, Meteorological Persistence (RainTomorrow = RainToday),
minimal-preprocessing Logistic Regression, and default HistGradientBoostingClassifier
on identical raw cleaned features (no domain feature engineering yet).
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
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_prep import chronological_split, load_and_clean_core
from src.metrics import (
    compute_classification_metrics,
    evaluate_by_group,
    find_best_threshold,
)

FIG_DIR = ROOT_DIR / "figures"
RES_DIR = ROOT_DIR / "results"
DPI = 180

# Raw cleaned features only (Date, target, RainTomorrow, and ClimateZone excluded)
NUM_COLS = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm",
    "Cloud9am_is_obscured", "Cloud3pm_is_obscured",
]
CAT_COLS = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]
RAW_FEATURE_COLS = NUM_COLS + CAT_COLS


def build_logreg_pipeline() -> Pipeline:
    """Create minimal Train-only preprocessing + default L2 Logistic Regression pipeline."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_COLS),
            ("cat", cat_pipe, CAT_COLS),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def prepare_tree_frame(df: pd.DataFrame, cat_categories: dict[str, pd.Index] | None = None):
    """Prepare raw DataFrame for HistGradientBoosting, freezing train categories and keeping NaNs."""
    X = df[RAW_FEATURE_COLS].copy()
    if cat_categories is None:
        cat_categories = {}
        for col in CAT_COLS:
            cats = pd.Index(sorted(X[col].dropna().unique()))
            cat_categories[col] = cats
            X[col] = pd.Categorical(X[col], categories=cats)
    else:
        for col in CAT_COLS:
            X[col] = pd.Categorical(X[col], categories=cat_categories[col])
    return X, cat_categories


def evaluate_persistence(train: pd.DataFrame, val: pd.DataFrame) -> tuple[np.ndarray, dict[str, float]]:
    """Compute empirical train probabilities and literal RainToday == 'Yes' rule metrics."""
    rt_train = train["RainToday"].fillna("Missing")
    prob_map = train.assign(_rt=rt_train).groupby("_rt")["target"].mean().to_dict()
    default_prob = float(train["target"].mean())

    rt_val = val["RainToday"].fillna("Missing")
    y_prob = rt_val.map(prob_map).fillna(default_prob).to_numpy(dtype=float)

    # Literal persistence decision: RainToday == 'Yes' -> 1 (threshold 0.40 separates Yes from No/Missing)
    metrics = compute_classification_metrics(val["target"], y_prob, threshold=0.40)
    return y_prob, metrics


def clean_feature_name(raw_name: str) -> str:
    """Strip ColumnTransformer prefixes for readable plots."""
    return raw_name.replace("num__", "").replace("cat__", "")


def plot_baseline_curves(
    y_val: np.ndarray,
    probs: dict[str, np.ndarray],
    persist_prob: np.ndarray,
    persist_metrics: dict[str, float],
    out_path: Path,
) -> None:
    """Plot 1x3 Precision-Recall, ROC, and Reliability (Calibration) curves on 2016 Validation."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    palette = {
        "Logistic Regression (raw)": "#2b6cb0",
        "HistGradientBoosting (raw)": "#2f855a",
    }

    # Panel A: Precision-Recall
    ax = axes[0]
    prevalence = y_val.mean()
    for name, p in probs.items():
        prec, rec, _ = precision_recall_curve(y_val, p)
        m = compute_classification_metrics(y_val, p)
        ax.plot(rec, prec, lw=2.1, color=palette[name], label=f"{name} (PR-AUC={m['pr_auc']:.3f})")
    ax.scatter(
        [persist_metrics["recall"]], [persist_metrics["precision"]],
        color="#dd6b20", s=85, zorder=6, marker="D",
        label=f"Persistence (P={persist_metrics['precision']:.2f}, R={persist_metrics['recall']:.2f})",
    )
    ax.axhline(prevalence, color="#718096", linestyle="--", lw=1.2, label=f"No-Skill ({prevalence:.3f})")
    ax.set_title("A. Precision–Recall Curve (2016 Val)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: ROC
    ax = axes[1]
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_val, p)
        m = compute_classification_metrics(y_val, p)
        ax.plot(fpr, tpr, lw=2.1, color=palette[name], label=f"{name} (ROC-AUC={m['roc_auc']:.3f})")
    persist_pred = (persist_prob >= 0.40).astype(int)
    persist_fpr = float(((persist_pred == 1) & (y_val == 0)).sum() / (y_val == 0).sum())
    ax.scatter(
        [persist_fpr], [persist_metrics["recall"]],
        color="#dd6b20", s=85, zorder=6, marker="D",
        label=f"Persistence (FPR={persist_fpr:.2f}, TPR={persist_metrics['recall']:.2f})",
    )
    ax.plot([0, 1], [0, 1], color="#718096", linestyle="--", lw=1.2, label="Random (0.500)")
    ax.set_title("B. ROC Curve (2016 Val)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel C: Calibration (Reliability)
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="#718096", linestyle="--", lw=1.2, label="Perfectly Calibrated")
    for name, p in probs.items():
        frac_pos, mean_pred = calibration_curve(y_val, p, n_bins=10, strategy="quantile")
        m = compute_classification_metrics(y_val, p)
        ax.plot(mean_pred, frac_pos, "-o", lw=2.0, ms=5.5, color=palette[name],
                label=f"{name} (Brier={m['brier_score']:.4f})")
    ax.set_title("C. Probability Calibration (10 Quantile Bins)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Rain Frequency")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Section 4 Raw-Feature Baselines on 2016 Validation (No Feature Engineering)",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_logreg_coefficients(pipe: Pipeline, out_path: Path) -> pd.DataFrame:
    """Plot Top 10 positive and Top 10 negative Logistic Regression coefficients."""
    sns.set_theme(style="whitegrid", context="notebook")
    feat_names = [clean_feature_name(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    coefs = pipe.named_steps["clf"].coef_[0]
    coef_df = pd.DataFrame({"feature": feat_names, "coef": coefs})

    top_pos = coef_df.sort_values("coef", ascending=False).head(10)
    top_neg = coef_df.sort_values("coef", ascending=True).head(10)
    combined = pd.concat([top_neg, top_pos]).sort_values("coef", ascending=True)

    colors = ["#c53030" if c < 0 else "#2b6cb0" for c in combined["coef"]]
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    ax.barh(combined["feature"], combined["coef"], color=colors, height=0.7)
    ax.axvline(0, color="#2d3748", lw=1.0)

    for y_idx, val in enumerate(combined["coef"]):
        offset = 0.025 if val >= 0 else -0.025
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, y_idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)

    max_abs = combined["coef"].abs().max()
    ax.set_xlim(-max_abs * 1.24, max_abs * 1.24)
    ax.set_title(
        "Top 10 Positive & Negative Logistic Regression Weights (Raw Features, Standard-Scaled Numerics)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Log-Odds Coefficient (beta)")
    ax.set_ylabel("Feature")

    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return coef_df


def main() -> None:
    """Fit Section 4 baselines on <= 2015 Train, evaluate on 2016 Val, and export artifacts."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_core(ROOT_DIR / "weatherAUS.csv")
    train, val, _ = chronological_split(df)
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()

    records = []

    # 1. Dummy Majority Baseline (predict train prevalence as probability, always 0 hard label)
    dummy_prob = np.full(len(y_val), float(y_train.mean()))
    dummy_m = compute_classification_metrics(y_val, dummy_prob, threshold=0.50)
    records.append({"model": "Dummy Always 'No'", "threshold": 0.50, **dummy_m})

    # 2. Meteorological Persistence Baseline
    p_persist, persist_m = evaluate_persistence(train, val)
    records.append({"model": "Persistence (RainToday)", "threshold": 0.40, **persist_m})

    # 3. Minimal-Preprocessing Logistic Regression
    logreg_pipe = build_logreg_pipeline()
    logreg_pipe.fit(train[RAW_FEATURE_COLS], y_train)
    p_logreg = logreg_pipe.predict_proba(val[RAW_FEATURE_COLS])[:, 1]
    t_logreg, _ = find_best_threshold(y_val, p_logreg, metric="f1")
    records.append({"model": "Logistic Regression (raw, @0.50)", "threshold": 0.50,
                    **compute_classification_metrics(y_val, p_logreg, threshold=0.50)})
    records.append({"model": "Logistic Regression (raw, @tuned)", "threshold": t_logreg,
                    **compute_classification_metrics(y_val, p_logreg, threshold=t_logreg)})

    # 4. Default HistGradientBoostingClassifier (native NaNs & native categoricals)
    X_train_hgb, train_cats = prepare_tree_frame(train)
    X_val_hgb, _ = prepare_tree_frame(val, cat_categories=train_cats)
    hgb_clf = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42)
    hgb_clf.fit(X_train_hgb, y_train)
    p_hgb = hgb_clf.predict_proba(X_val_hgb)[:, 1]
    t_hgb, _ = find_best_threshold(y_val, p_hgb, metric="f1")
    records.append({"model": "HistGradientBoosting (raw, @0.50)", "threshold": 0.50,
                    **compute_classification_metrics(y_val, p_hgb, threshold=0.50)})
    records.append({"model": "HistGradientBoosting (raw, @tuned)", "threshold": t_hgb,
                    **compute_classification_metrics(y_val, p_hgb, threshold=t_hgb)})

    res_df = pd.DataFrame(records)
    res_df.to_csv(RES_DIR / "section4_baselines_val2016.csv", index=False)

    print("=== Section 4: 2016 Validation Leaderboard (n = {:,}) ===".format(len(val)))
    print(res_df.round(4).to_string(index=False))

    # Plots
    plot_baseline_curves(
        y_val,
        {"Logistic Regression (raw)": p_logreg, "HistGradientBoosting (raw)": p_hgb},
        p_persist,
        persist_m,
        FIG_DIR / "fig4_1_baseline_curves.png",
    )
    coef_df = plot_logreg_coefficients(logreg_pipe, FIG_DIR / "fig4_2_logreg_coefficients.png")

    print("\n=== Top 10 Positive Logistic Regression Weights ===")
    print(coef_df.sort_values("coef", ascending=False).head(10).round(4).to_string(index=False))
    print("\n=== Top 10 Negative Logistic Regression Weights ===")
    print(coef_df.sort_values("coef", ascending=True).head(10).round(4).to_string(index=False))

    print("\n=== Regional Breakdown on 2016 Validation (Tuned Thresholds) ===")
    print("--- Logistic Regression (@{:.3f}) ---".format(t_logreg))
    print(evaluate_by_group(val, y_val, p_logreg, "ClimateZone", threshold=t_logreg).to_string(index=False))
    print("\n--- HistGradientBoosting (@{:.3f}) ---".format(t_hgb))
    print(evaluate_by_group(val, y_val, p_hgb, "ClimateZone", threshold=t_hgb).to_string(index=False))


if __name__ == "__main__":
    main()
