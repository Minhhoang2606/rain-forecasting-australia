"""Final held-out 2017 test evaluation, regional breakdown, TreeSHAP, and error analysis.

Trains each locked Section 6 candidate once on combined <= 2016 data (133,727 rows)
using frozen hyperparameters and 2016-validated thresholds, then evaluates untouched
on 2017 Test (n = 8,466) and exports tables and three publication-ready figures.
"""

import importlib.util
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
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from matplotlib.patches import Patch
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_prep import chronological_split
from src.metrics import compute_classification_metrics, evaluate_by_group

# Import Stage 4 feature builders and linear pipeline cleanly from Section 6 module
_spec = importlib.util.spec_from_file_location("s6", ROOT_DIR / "scripts" / "05_model_tuning_calibration.py")
s6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s6)

FIG_DIR = ROOT_DIR / "figures"
RES_DIR = ROOT_DIR / "results"
DPI = 180


def build_raw_logreg_pipeline() -> Pipeline:
    """Create the Section 4 raw-feature minimal Logistic Regression pipeline."""
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), s6.RAW_NUM),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), s6.RAW_CAT),
    ])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42))])


def classify_feature_group(name: str) -> str:
    """Map Stage 4 feature names into five human-readable origin groups for SHAP plots."""
    if name.startswith("nbr_") or name in ("Latitude", "Longitude"):
        return "Spatial Neighbor"
    if "_lag" in name or "_roll3d_" in name or "_delta1d" in name:
        return "Lag / Rolling"
    if name in s6.INTRADAY_SEASON_NUM or name == "Month":
        return "Intra-day Delta / Season"
    if any(name.startswith(p) for p in ("WindGustDir_", "WindDir9am_", "WindDir3pm_")):
        return "Wind Vector"
    return "Raw Observation"


def plot_regional_and_station(
    region_df: pd.DataFrame,
    station_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot 2017 Test PR-AUC by climate zone and station-level CatBoost vs. LogReg scatter."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.5))

    # Panel A: Grouped bar chart by ClimateZone
    ax = axes[0]
    zone_order = ["Temperate Coastal", "Tropical / Subtropical", "Temperate Inland", "Arid / Semi-Arid"]
    models_order = ["LogReg (Raw)", "LogReg (Stage 4)", "CatBoost (Stage 4)"]
    colors = {"LogReg (Raw)": "#a0aec0", "LogReg (Stage 4)": "#2b6cb0", "CatBoost (Stage 4)": "#2f855a"}

    x = np.arange(len(zone_order))
    width = 0.25
    for i, mname in enumerate(models_order):
        sub = region_df[region_df["model"] == mname].set_index("ClimateZone").reindex(zone_order)
        bars = ax.bar(x + (i - 1) * width, sub["pr_auc"], width=width, color=colors[mname], label=mname)
        for bar, val in zip(bars, sub["pr_auc"]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a202c")

    ax.set_xticks(x)
    ax.set_xticklabels(["Temperate\nCoastal", "Tropical /\nSubtropical", "Temperate\nInland", "Arid /\nSemi-Arid"], fontsize=9.2)
    ax.set_ylim(0.45, 0.88)
    ax.set_ylabel("PR-AUC (2017 Held-Out Test)")
    ax.set_title("A. Regional PR-AUC by Climate Zone (2017 Test)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel B: Station-level scatter (49 stations)
    ax = axes[1]
    zone_colors = {
        "Temperate Coastal": "#2b6cb0",
        "Tropical / Subtropical": "#dd6b20",
        "Temperate Inland": "#2f855a",
        "Arid / Semi-Arid": "#805ad5",
    }
    for zone in zone_order:
        sub = station_df[station_df["ClimateZone"] == zone]
        ax.scatter(sub["lr4_pr_auc"], sub["cb_pr_auc"], s=58, alpha=0.88,
                   color=zone_colors[zone], edgecolors="white", linewidth=0.7, label=zone)

    lims = [
        min(station_df["lr4_pr_auc"].min(), station_df["cb_pr_auc"].min()) - 0.04,
        max(station_df["lr4_pr_auc"].max(), station_df["cb_pr_auc"].max()) + 0.04,
    ]
    ax.plot(lims, lims, "--", color="#4a5568", lw=1.3, label="Parity (CatBoost = LogReg)")

    # Annotate representative stations with non-overlapping offsets
    label_offsets = {
        "Darwin": (-42, 4),
        "Cairns": (18, 12),
        "Sydney": (-50, 20),
        "Portland": (16, -14),
        "Woomera": (-56, 18),
        "AliceSprings": (10, -4),
    }
    for st_name, (dx, dy) in label_offsets.items():
        row = station_df[station_df["Location"] == st_name]
        if not row.empty:
            rx, ry = float(row["lr4_pr_auc"].iloc[0]), float(row["cb_pr_auc"].iloc[0])
            ax.annotate(
                st_name,
                (rx, ry),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.0,
                fontweight="bold",
                color="#1a202c",
                arrowprops={"arrowstyle": "-", "color": "#718096", "lw": 0.8},
            )

    cb_wins = int((station_df["cb_pr_auc"] > station_df["lr4_pr_auc"]).sum())
    ax.text(0.04, 0.94, f"CatBoost wins {cb_wins} / {len(station_df)} stations",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.2, fontweight="bold",
            color="#22543d", bbox={"boxstyle": "round,pad=0.3", "fc": "#f0fff4", "ec": "#9ae6b4"})
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("LogReg (Stage 4) Station PR-AUC")
    ax.set_ylabel("CatBoost (Stage 4) Station PR-AUC")
    ax.set_title("B. Per-Station PR-AUC Across All 49 Stations (2017 Test)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Section 7 Regional & Station-Level Generalization on Held-Out 2017 Test (n = 8,466)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_shap_summary(
    shap_top: pd.DataFrame,
    X_test: pd.DataFrame,
    shap_vals: np.ndarray,
    hum_idx: int,
    out_path: Path,
) -> None:
    """Plot Top 15 CatBoost mean |SHAP| drivers and Humidity3pm x Pressure3pm dependence."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Panel A: Top 15 mean |SHAP| grouped by feature origin
    ax = axes[0]
    group_colors = {
        "Raw Observation": "#4a5568",
        "Intra-day Delta / Season": "#2b6cb0",
        "Lag / Rolling": "#dd6b20",
        "Spatial Neighbor": "#2f855a",
        "Wind Vector": "#805ad5",
    }
    top15 = shap_top.head(15).sort_values("mean_abs_shap", ascending=True)
    bar_colors = [group_colors[g] for g in top15["group"]]
    bars = ax.barh(top15["feature"], top15["mean_abs_shap"], color=bar_colors, height=0.7)
    for bar, val in zip(bars, top15["mean_abs_shap"]):
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                va="center", ha="left", fontsize=8.2, color="#1a202c")

    legend_handles = [Patch(facecolor=c, label=g) for g, c in group_colors.items() if g in top15["group"].values]
    ax.set_xlim(0, top15["mean_abs_shap"].max() * 1.18)
    ax.set_xlabel("Mean |SHAP value| (log-odds impact on 2017 Test)")
    ax.set_title("A. Top 15 CatBoost Drivers on 2017 Test", fontsize=11.5, fontweight="bold")
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.2, frameon=True)

    # Panel B: Non-linear Humidity3pm x Pressure3pm interaction
    ax = axes[1]
    hum = X_test["Humidity3pm"].to_numpy()
    pres = X_test["Pressure3pm"].to_numpy()
    hum_shap = shap_vals[:, hum_idx]
    valid = (~np.isnan(hum)) & (~np.isnan(pres))

    p_low, p_high = np.percentile(pres[valid], [2, 98])
    sc = ax.scatter(
        hum[valid], hum_shap[valid], c=pres[valid], cmap="coolwarm_r",
        vmin=p_low, vmax=p_high, s=11, alpha=0.55, edgecolors="none",
    )
    ax.axhline(0.0, color="#2d3748", linestyle="--", lw=1.1)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Pressure3pm (hPa)", fontsize=9.5)
    ax.set_xlabel("Humidity3pm (%)")
    ax.set_ylabel("SHAP value for Humidity3pm (log-odds)")
    ax.set_title("B. Non-Linear Interaction: Humidity3pm × Pressure3pm", fontsize=11.5, fontweight="bold")

    fig.suptitle(
        "CatBoost Exact TreeSHAP Interpretability on Held-Out 2017 Test",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_error_and_calibration(
    bucket_df: pd.DataFrame,
    y_test: np.ndarray,
    test_probs: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot CatBoost error rate by actual next-day rainfall bucket and 2017 Test calibration."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))

    # Panel A: Error concentration near the 1.0 mm binary cutoff
    ax = axes[0]
    b_colors = ["#2b6cb0", "#dd6b20", "#c53030", "#718096", "#2f855a"]
    bars = ax.bar(bucket_df["bucket"], bucket_df["error_rate_pct"], color=b_colors, width=0.62, alpha=0.9)
    for bar, (_, row) in zip(bars, bucket_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            row["error_rate_pct"] + 1.2,
            f"{row['error_rate_pct']:.1f}%\n(n={int(row['n_rows']):,})",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1a202c",
        )
    ax.set_ylim(0, bucket_df["error_rate_pct"].max() + 14)
    ax.set_ylabel("Classification Error Rate (%) at Threshold 0.355")
    ax.set_title("A. Where CatBoost Errors Concentrate (Next-Day Rainfall)", fontsize=11.5, fontweight="bold")
    ax.tick_params(axis="x", labelsize=8.8)

    # Panel B: Held-out 2017 out-of-time calibration curves
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color="#718096", linestyle="--", lw=1.3, label="Perfectly Calibrated")
    styles = {
        "CatBoost (Stage 4)": "#2f855a",
        "LightGBM (Stage 4)": "#dd6b20",
        "LogReg (Stage 4)": "#2b6cb0",
    }
    for name, color in styles.items():
        p = test_probs[name]
        frac_pos, mean_pred = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        brier = compute_classification_metrics(y_test, p)["brier_score"]
        ece = s6.compute_ece(y_test, p, n_bins=10)
        ax.plot(mean_pred, frac_pos, "-o", lw=2.0, ms=5.2, color=color,
                label=f"{name} (Brier={brier:.4f}, ECE={ece:.4f})")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Rain Frequency (2017 Test)")
    ax.set_title("B. Out-of-Time Probability Calibration on 2017 Test", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Section 7 Failure-Mode Analysis & Out-of-Time Calibration (2017 Test)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Train locked models on <= 2016, evaluate once on 2017 Test, and save all Section 7 artifacts."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    configs = json.loads((RES_DIR / "section6_best_configs.json").read_text(encoding="utf-8"))
    best_cfg = configs["best_models"]

    df = s6.build_stage4_dataset()
    train_df, val_df, test_df = chronological_split(df)
    train_full = pd.concat([train_df, val_df], axis=0).reset_index(drop=True)
    y_full = train_full["target"].to_numpy()
    y_test = test_df["target"].to_numpy()

    tree_cols, cat_cols = s6.get_tree_columns(include_wind_vecs=configs["include_wind_vecs_for_trees"])
    X_full_tree, X_test_tree = s6.prepare_tree_frames(train_full, test_df, tree_cols, cat_cols, fill_cat_str=False)
    X_full_cb, X_test_cb = s6.prepare_tree_frames(train_full, test_df, tree_cols, cat_cols, fill_cat_str=True)

    # 1. Dummy Always 'No'
    p_dummy = np.full(len(y_test), float(y_full.mean()))

    # 2. Meteorological Persistence (empirical train_full conditional probs, threshold 0.40)
    rt_full = train_full["RainToday"].fillna("Missing")
    rt_map = train_full.assign(_rt=rt_full).groupby("_rt")["target"].mean().to_dict()
    p_persist = test_df["RainToday"].fillna("Missing").map(rt_map).fillna(float(y_full.mean())).to_numpy(dtype=float)

    # 3. Logistic Regression (Section 4 Raw)
    lr_raw_pipe = build_raw_logreg_pipeline()
    lr_raw_pipe.fit(train_full[s6.RAW_NUM + s6.RAW_CAT], y_full)
    p_lr_raw = lr_raw_pipe.predict_proba(test_df[s6.RAW_NUM + s6.RAW_CAT])[:, 1]

    # 4. Logistic Regression (Stage 4 Engineered)
    lr4_pipe = s6.build_stage4_logreg_pipeline(c_val=best_cfg["Logistic Regression (Stage 4)"]["params"]["C"])
    lr4_pipe.fit(train_full, y_full)
    p_lr4 = lr4_pipe.predict_proba(test_df)[:, 1]

    # 5. LightGBM (Stage 4 Tuned)
    lgb_params = best_cfg["LightGBM"]["params"]
    lgb_clf = LGBMClassifier(subsample=0.8, subsample_freq=1, random_state=42, n_jobs=-1, verbose=-1, **lgb_params)
    lgb_clf.fit(X_full_tree, y_full)
    p_lgb = lgb_clf.predict_proba(X_test_tree)[:, 1]

    # 6. CatBoost (Stage 4 Tuned, Champion)
    cb_params = best_cfg["CatBoost"]["params"]
    cb_clf = CatBoostClassifier(
        eval_metric="Logloss", cat_features=cat_cols, random_seed=42,
        verbose=0, allow_writing_files=False, **cb_params,
    )
    cb_clf.fit(X_full_cb, y_full)
    p_cb = cb_clf.predict_proba(X_test_cb)[:, 1]

    # Locked thresholds from 2016 validation
    candidates = [
        ("Dummy Always 'No'", p_dummy, 0.50),
        ("Persistence (RainToday)", p_persist, 0.40),
        ("LogReg (Raw)", p_lr_raw, 0.300),
        ("LogReg (Stage 4)", p_lr4, best_cfg["Logistic Regression (Stage 4)"]["best_thresh"]),
        ("LightGBM (Stage 4)", p_lgb, best_cfg["LightGBM"]["best_thresh"]),
        ("CatBoost (Stage 4)", p_cb, best_cfg["CatBoost"]["best_thresh"]),
    ]

    leaderboard_rows = []
    for name, prob, thresh in candidates:
        m = compute_classification_metrics(y_test, prob, threshold=thresh)
        leaderboard_rows.append({
            "model": name,
            "locked_thresh": thresh,
            "pr_auc": m["pr_auc"],
            "roc_auc": m["roc_auc"],
            "log_loss": m["log_loss"],
            "brier_score": m["brier_score"],
            "ece_10": s6.compute_ece(y_test, prob, n_bins=10),
            "f1": m["f1"],
            "mcc": m["mcc"],
            "precision": m["precision"],
            "recall": m["recall"],
            "accuracy": m["accuracy"],
        })
    lb_df = pd.DataFrame(leaderboard_rows)
    lb_df.to_csv(RES_DIR / "section7_test2017_leaderboard.csv", index=False)

    print(f"=== Section 7: Held-Out 2017 Test Leaderboard (n = {len(test_df):,}, rain = {y_test.mean()*100:.2f}%) ===")
    print(lb_df.round(4).to_string(index=False))

    # Regional breakdown (ClimateZone)
    reg_parts = []
    for name, prob, thresh in (
        ("LogReg (Raw)", p_lr_raw, 0.300),
        ("LogReg (Stage 4)", p_lr4, best_cfg["Logistic Regression (Stage 4)"]["best_thresh"]),
        ("CatBoost (Stage 4)", p_cb, best_cfg["CatBoost"]["best_thresh"]),
    ):
        g = evaluate_by_group(test_df, y_test, prob, "ClimateZone", threshold=thresh)
        g.insert(0, "model", name)
        reg_parts.append(g)
    region_df = pd.concat(reg_parts, ignore_index=True)
    region_df.to_csv(RES_DIR / "section7_test2017_by_region.csv", index=False)
    print("\n=== 2017 Test Regional Breakdown ===")
    print(region_df.to_string(index=False))

    # Per-station breakdown (49 stations) + Sunshine sensor availability comparison
    sun_avail = df.groupby("Location")["Sunshine"].apply(lambda s: s.notna().any()).to_dict()
    st_rows = []
    t_lr4 = best_cfg["Logistic Regression (Stage 4)"]["best_thresh"]
    t_cb = best_cfg["CatBoost"]["best_thresh"]
    for loc, grp in test_df.assign(p_lr4=p_lr4, p_cb=p_cb).groupby("Location"):
        yt = grp["target"].to_numpy()
        m_lr = compute_classification_metrics(yt, grp["p_lr4"], threshold=t_lr4)
        m_cb = compute_classification_metrics(yt, grp["p_cb"], threshold=t_cb)
        st_rows.append({
            "Location": loc,
            "ClimateZone": grp["ClimateZone"].iloc[0],
            "has_sunshine_sensor": bool(sun_avail[loc]),
            "n_rows": len(grp),
            "rain_rate_pct": round(yt.mean() * 100, 2),
            "lr4_pr_auc": round(m_lr["pr_auc"], 4),
            "cb_pr_auc": round(m_cb["pr_auc"], 4),
            "cb_roc_auc": round(m_cb["roc_auc"], 4),
            "cb_brier": round(m_cb["brier_score"], 4),
            "cb_f1": round(m_cb["f1"], 4),
        })
    station_df = pd.DataFrame(st_rows)
    station_df.to_csv(RES_DIR / "section7_test2017_by_station.csv", index=False)

    print(f"\nCatBoost beats LogReg (Stage 4) on {(station_df['cb_pr_auc'] > station_df['lr4_pr_auc']).sum()}/49 stations.")
    print("Mean CatBoost PR-AUC by Sunshine sensor availability:")
    print(station_df.groupby("has_sunshine_sensor")[["lr4_pr_auc", "cb_pr_auc", "cb_roc_auc", "cb_f1"]].mean().round(4).to_string())

    # Exact native CatBoost TreeSHAP on all 2017 Test rows
    test_pool = Pool(X_test_cb, cat_features=cat_cols)
    shap_vals = cb_clf.get_feature_importance(test_pool, type="ShapValues")[:, :-1]
    mean_abs = np.abs(shap_vals).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature": tree_cols,
        "mean_abs_shap": mean_abs,
        "group": [classify_feature_group(c) for c in tree_cols],
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df.head(20).to_csv(RES_DIR / "section7_shap_top20.csv", index=False)
    print("\n=== Top 15 CatBoost Features by Mean |SHAP| (2017 Test) ===")
    print(shap_df.head(15).round(4).to_string(index=False))

    # Post-hoc error analysis by actual next-day rainfall magnitude (consecutive 2017 days)
    err_df = test_df[["Location", "Date", "Rainfall", "target"]].copy()
    err_df["p_cb"] = p_cb
    err_df["pred_cb"] = (p_cb >= t_cb).astype(int)
    err_df = err_df.sort_values(["Location", "Date"]).copy()
    grp_err = err_df.groupby("Location", sort=False)
    is_next_day = grp_err["Date"].diff(-1).dt.days == -1
    err_df["NextDayRainfall"] = grp_err["Rainfall"].shift(-1).where(is_next_day)

    valid_err = err_df.dropna(subset=["NextDayRainfall"]).copy()
    valid_err["is_error"] = (valid_err["pred_cb"] != valid_err["target"]).astype(int)
    valid_err["fp"] = ((valid_err["pred_cb"] == 1) & (valid_err["target"] == 0)).astype(int)
    valid_err["fn"] = ((valid_err["pred_cb"] == 0) & (valid_err["target"] == 1)).astype(int)

    bins = [-0.01, 0.05, 1.0, 2.5, 10.0, 1000.0]
    labels = ["0.0 mm\n(Dry / No)", "0.1–1.0 mm\n(Trace / No)", "1.1–2.5 mm\n(Light / Yes)",
              "2.6–10.0 mm\n(Mod / Yes)", "> 10.0 mm\n(Heavy / Yes)"]
    valid_err["bucket"] = pd.cut(valid_err["NextDayRainfall"], bins=bins, labels=labels)
    bucket_df = (
        valid_err.groupby("bucket", observed=True)
        .agg(
            n_rows=("is_error", "size"),
            errors=("is_error", "sum"),
            fp=("fp", "sum"),
            fn=("fn", "sum"),
            error_rate_pct=("is_error", lambda s: s.mean() * 100),
            mean_pred_prob=("p_cb", "mean"),
        )
        .reset_index()
    )
    bucket_df.to_csv(RES_DIR / "section7_error_buckets.csv", index=False)
    print(f"\n=== CatBoost Error Rate by Next-Day Rainfall (n = {len(valid_err):,} consecutive 2017 days) ===")
    print(bucket_df.round(3).to_string(index=False))

    # Generate all 3 Section 7 figures
    plot_regional_and_station(region_df, station_df, FIG_DIR / "fig7_1_test2017_regional.png")
    hum_idx = tree_cols.index("Humidity3pm")
    plot_shap_summary(shap_df, X_test_cb, shap_vals, hum_idx, FIG_DIR / "fig7_2_shap_interpretability.png")
    plot_error_and_calibration(
        bucket_df, y_test,
        {"CatBoost (Stage 4)": p_cb, "LightGBM (Stage 4)": p_lgb, "LogReg (Stage 4)": p_lr4},
        FIG_DIR / "fig7_3_error_analysis.png",
    )
    print("\nSaved all Section 7 CSVs and figures to results/ and figures/.")


if __name__ == "__main__":
    main()
