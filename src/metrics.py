"""Shared classification, calibration, threshold-tuning, and regional evaluation metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute ranking, probability calibration, and thresholded metrics for binary rain forecasting."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    # Clip probabilities slightly away from 0/1 so log_loss handles hard 0/1 baselines safely
    y_prob_clipped = np.clip(y_prob_arr, 1e-6, 1.0 - 1e-6)

    return {
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "log_loss": float(log_loss(y_true_arr, y_prob_clipped)),
        "brier_score": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
    }


def find_best_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    metric: str = "f1",
) -> tuple[float, float]:
    """Sweep decision thresholds on validation probabilities to maximize F1 or MCC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    scorer = f1_score if metric == "f1" else matthews_corrcoef

    best_thresh, best_score = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        score = float(scorer(y_true_arr, (y_prob_arr >= t).astype(int)))
        if score > best_score:
            best_score = score
            best_thresh = float(t)

    return round(best_thresh, 4), round(best_score, 4)


def evaluate_by_group(
    df_eval: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    group_col: str = "ClimateZone",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Evaluate ranking, calibration, and thresholded metrics disaggregated by climate zone or station."""
    tmp = pd.DataFrame({
        group_col: df_eval[group_col].values,
        "y_true": np.asarray(y_true, dtype=int),
        "y_prob": np.asarray(y_prob, dtype=float),
    })

    rows = []
    for group_val, grp in tmp.groupby(group_col, sort=True):
        m = compute_classification_metrics(grp["y_true"], grp["y_prob"], threshold=threshold)
        rows.append({
            group_col: group_val,
            "n_rows": len(grp),
            "rain_rate_pct": round(grp["y_true"].mean() * 100, 2),
            "pr_auc": round(m["pr_auc"], 4),
            "roc_auc": round(m["roc_auc"], 4),
            "brier_score": round(m["brier_score"], 4),
            "f1": round(m["f1"], 4),
            "mcc": round(m["mcc"], 4),
        })

    return pd.DataFrame(rows).sort_values("rain_rate_pct", ascending=False).reset_index(drop=True)
