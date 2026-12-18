"""Exploratory Data Analysis (EDA) script for weatherAUS.csv.

Generates six publication-quality figures covering structural missingness,
monthly observation gaps, gap-safe lag engineering, station-level rain rates,
distributional skew, and key predictive signals.
"""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "weatherAUS.csv"
FIG_DIR = ROOT_DIR / "figures"
DPI = 180


def load_weather_data(path: Path) -> pd.DataFrame:
    """Load weatherAUS.csv with parsed dates and assert no future-leaking columns."""
    df = pd.read_csv(path, parse_dates=["Date"])
    assert "RISK_MM" not in df.columns, "Unexpected future-leaking column RISK_MM"
    return df


def plot_missingness_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Plot station-by-feature missingness (%) heatmap across all 49 stations."""
    miss_pct = df.isna().mean() * 100
    cols_with_miss = miss_pct[miss_pct > 0].sort_values(ascending=False).index.tolist()

    # Compute missingness % per station and sort stations from highest to lowest
    station_miss = df.groupby("Location")[cols_with_miss].apply(lambda g: g.isna().mean() * 100)
    station_order = station_miss.mean(axis=1).sort_values(ascending=False).index
    station_miss = station_miss.loc[station_order]

    fig, ax = plt.subplots(figsize=(12.5, 11.5))
    sns.heatmap(
        station_miss,
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        linewidths=0.35,
        linecolor="#eeeeee",
        cbar_kws={"label": "Missing (%)", "shrink": 0.75},
        ax=ax,
    )
    ax.set_title(
        "Structural Missingness by Station and Feature (weatherAUS.csv, 49 Stations)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Features (ordered by global missingness)", fontsize=11, labelpad=8)
    ax.set_ylabel("Station (ordered by overall missingness)", fontsize=11, labelpad=8)
    ax.tick_params(axis="x", rotation=40, labelsize=9.5)
    ax.tick_params(axis="y", labelsize=8.5)
    plt.setp(ax.get_xticklabels(), ha="right")

    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_timeline(df: pd.DataFrame, out_path: Path) -> None:
    """Plot monthly observation counts over the full calendar range, highlighting zero-row months."""
    ym = df["Date"].dt.to_period("M")
    counts = ym.value_counts().sort_index()
    full_range = pd.period_range(counts.index.min(), counts.index.max(), freq="M")
    counts = counts.reindex(full_range, fill_value=0)

    dates = counts.index.to_timestamp()
    values = counts.values
    missing_mask = values == 0

    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(
        dates[~missing_mask],
        values[~missing_mask],
        width=24,
        color="#2b6cb0",
        alpha=0.88,
        label="Observed station-days / month",
    )

    # Mark the three completely absent calendar months prominently with staggered callouts
    missing_dates = list(dates[missing_mask])
    offsets = [
        (pd.Timedelta(days=0), 260, "center"),
        (pd.Timedelta(days=-150), 470, "center"),
        (pd.Timedelta(days=150), 260, "center"),
    ]
    for dt, (dx, y_text, ha) in zip(missing_dates, offsets):
        ax.axvline(dt, color="#c53030", linestyle="--", linewidth=1.6, alpha=0.85)
        ax.scatter([dt], [30], color="#c53030", s=55, zorder=5)
        ax.annotate(
            dt.strftime("%Y-%m\n(0 rows)"),
            xy=(dt, 30),
            xytext=(dt + dx, y_text),
            ha=ha,
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#9b2c2c",
            arrowprops={"arrowstyle": "->", "color": "#c53030", "lw": 1.1},
            bbox={"boxstyle": "round,pad=0.25", "fc": "#fff5f5", "ec": "#feb2b2"},
        )

    ax.annotate(
        "Station ramp-up\n(2007: 61 rows,\n2008: 2,270 rows)",
        xy=(pd.Timestamp("2008-05-01"), 260),
        xytext=(pd.Timestamp("2008-02-01"), 1150),
        ha="left",
        fontsize=8.5,
        color="#2d3748",
        arrowprops={"arrowstyle": "->", "color": "#4a5568", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#edf2f7", "ec": "#cbd5e0"},
    )

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(pd.Timestamp("2007-09-01"), pd.Timestamp("2017-08-01"))
    ax.set_ylim(0, 1750)
    ax.set_title(
        "Monthly Observation Volume Across All 49 Stations (2007-11 to 2017-06)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Calendar Month", fontsize=11)
    ax.set_ylabel("Total Rows Across All Stations", fontsize=11)
    ax.legend(loc="upper right", frameon=True)

    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_gap_safe_lag_diagram(df: pd.DataFrame, out_path: Path) -> None:
    """Compare naive .shift(1) vs. date-checked .shift(1) (Method A) on real Sydney data."""
    sub = (
        df[(df["Location"] == "Sydney") & (df["Date"].between("2011-03-28", "2011-05-05"))]
        .sort_values("Date")
        .copy()
    )
    mar = sub[sub["Date"] <= "2011-03-31"]
    may = sub[sub["Date"] >= "2011-05-01"]

    mar_end_dt, mar_end_p = mar["Date"].iloc[-1], mar["Pressure3pm"].iloc[-1]
    may_start_dt, may_start_p = may["Date"].iloc[0], may["Pressure3pm"].iloc[0]
    may_day2_dt, may_day2_p = may["Date"].iloc[1], may["Pressure3pm"].iloc[1]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), sharey=True)
    tick_dates = pd.to_datetime([
        "2011-03-28", "2011-04-04", "2011-04-11", "2011-04-18", "2011-04-25", "2011-05-02"
    ])

    # Panel A: Naive row-index .shift(1) bridging the 30-day gap
    ax = axes[0]
    ax.axvspan(pd.Timestamp("2011-04-01"), pd.Timestamp("2011-04-30"),
               color="#fff5f5", alpha=0.85, zorder=0)
    ax.plot(mar["Date"], mar["Pressure3pm"], "-o", color="#2b6cb0", lw=2, ms=6,
            label="Real Sydney observations")
    ax.plot(may["Date"], may["Pressure3pm"], "-o", color="#2b6cb0", lw=2, ms=6)
    ax.plot([mar_end_dt, may_start_dt], [mar_end_p, mar_end_p], "--", color="#c53030", lw=2)
    ax.scatter([may_start_dt], [mar_end_p], marker="X", s=110, color="#c53030", zorder=6,
               label="Corrupted lag1 assigned to May 1")

    ax.text(pd.Timestamp("2011-04-15"), 1028.2, "Missing month: 2011-04\n(30 calendar days absent)",
            ha="center", va="top", fontsize=9, fontweight="bold", color="#9b2c2c")
    ax.annotate(
        f"WRONG: .shift(1) copies Mar 31 ({mar_end_p:.1f})\n"
        f"to May 1 ({may_start_p:.1f}) -> fake {may_start_p - mar_end_p:+.1f} hPa drop!",
        xy=(may_start_dt, mar_end_p),
        xytext=(pd.Timestamp("2011-04-15"), 1018.8),
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="#9b2c2c",
        arrowprops={"arrowstyle": "->", "color": "#c53030", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fff5f5", "ec": "#feb2b2"},
    )
    ax.set_title("A. Naive .shift(1) — Row-Index Shift Leaks Across Gap", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Pressure at 3pm (hPa)", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel B: Method A — Date.diff(1).dt.days == 1 guard with .where()
    ax = axes[1]
    ax.axvspan(pd.Timestamp("2011-04-01"), pd.Timestamp("2011-04-30"),
               color="#f0fff4", alpha=0.7, zorder=0)
    ax.plot(mar["Date"], mar["Pressure3pm"], "-o", color="#2b6cb0", lw=2, ms=6,
            label="Real Sydney observations")
    ax.plot(may["Date"], may["Pressure3pm"], "-o", color="#2b6cb0", lw=2, ms=6)
    ax.scatter([may_start_dt], [may_start_p], facecolors="none", edgecolors="#2f855a",
               linewidths=2.4, s=170, zorder=6, label="lag1 masked to NaN (gap != 1 day)")

    ax.text(pd.Timestamp("2011-04-15"), 1028.2, "Calendar jump: Date.diff() = 31 days (≠ 1)",
            ha="center", va="top", fontsize=9, fontweight="bold", color="#22543d")
    ax.annotate(
        "SAFE: 31 days != 1\n.where() sets May 1 lag1 = NaN",
        xy=(may_start_dt, may_start_p),
        xytext=(pd.Timestamp("2011-04-14"), 1018.8),
        ha="center",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="#22543d",
        arrowprops={"arrowstyle": "->", "color": "#2f855a", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f0fff4", "ec": "#9ae6b4"},
    )
    ax.annotate(
        f"Date.diff() == 1 day\nMay 2 gets valid lag1 ({may_start_p:.1f})",
        xy=(may_day2_dt, may_day2_p),
        xytext=(pd.Timestamp("2011-04-21"), 1023.2),
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#22543d",
        arrowprops={"arrowstyle": "->", "color": "#2f855a", "lw": 1.2, "connectionstyle": "arc3,rad=-0.2"},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f0fff4", "ec": "#9ae6b4"},
    )
    ax.set_title("B. Date-Checked .shift(1) (Date.diff() == 1) — Gap-Safe Lags", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    for ax in axes:
        ax.set_xticks(tick_dates)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set_xlim(pd.Timestamp("2011-03-27"), pd.Timestamp("2011-05-06"))
        ax.set_ylim(1009.5, 1029.5)
        ax.set_xlabel("Date (2011)", fontsize=10.5)

    fig.suptitle(
        "Why Checking Calendar Date Differences Prevents Lag Leakage Across Missing Months (Sydney, 2011)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5, -0.02,
        "Method: is_k_days = Date.diff(k).dt.days == k   ->   col.shift(k).where(is_k_days)   "
        "(no synthetic rows needed; use rolling('3D', on='Date') for rolling stats)",
        ha="center", va="top", fontsize=9.2, color="#2d3748",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#edf2f7", "ec": "#cbd5e0"},
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_station_rain_rates(df: pd.DataFrame, out_path: Path) -> None:
    """Plot RainTomorrow positive rate (%) for each station, sorted from driest to wettest."""
    df_valid = df.dropna(subset=["RainTomorrow"]).copy()
    df_valid["target"] = (df_valid["RainTomorrow"] == "Yes").astype(int)
    global_rate = df_valid["target"].mean() * 100

    station_rates = (df_valid.groupby("Location")["target"].mean() * 100).sort_values(ascending=True)
    colors = ["#dd6b20" if i < 3 else "#2b6cb0" if i >= len(station_rates) - 3 else "#718096"
              for i in range(len(station_rates))]

    fig, ax = plt.subplots(figsize=(10.5, 11.5))
    bars = ax.barh(station_rates.index, station_rates.values, color=colors, height=0.72)
    ax.axvline(global_rate, color="#c53030", linestyle="--", linewidth=1.6,
               label=f"Global Mean ({global_rate:.2f}%)")

    for i, (bar, val) in enumerate(zip(bars, station_rates.values)):
        if i < 3 or i >= len(station_rates) - 3:
            ax.text(val + 0.45, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                    va="center", ha="left", fontsize=8.5, fontweight="bold", color="#1a202c")

    ax.set_xlim(0, 42)
    ax.set_title(
        "RainTomorrow Positive Rate by Station (49 Stations, Driest vs. Wettest Climates)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("RainTomorrow = 'Yes' Rate (%)", fontsize=11)
    ax.set_ylabel("Station", fontsize=11)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.legend(loc="lower right", frameon=True)

    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_skew_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """Plot raw (log-y) vs. log1p distributions for heavily skewed Rainfall and Evaporation."""
    rain = df["Rainfall"].dropna()
    evap = df["Evaporation"].dropna()
    rain_log = np.log1p(rain)
    evap_log = np.log1p(evap)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    box_style = {"boxstyle": "round,pad=0.35", "fc": "#f7fafc", "ec": "#cbd5e0"}

    # Panel A: Rainfall raw scale (log-y so the 371.0 mm storm tail remains visible)
    ax = axes[0, 0]
    ax.hist(rain, bins=60, color="#2b6cb0", edgecolor="white", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_title("A. Rainfall — Raw Scale (Log Y-Axis)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Rainfall (mm)")
    ax.set_ylabel("Count (log scale)")
    ax.text(
        0.96, 0.92,
        f"Skew: {rain.skew():.2f}\nZero-rain: {(rain == 0).mean() * 100:.1f}%\n"
        f"99th pct: {rain.quantile(0.99):.1f} mm\nMax: {rain.max():.1f} mm",
        transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=box_style,
    )

    # Panel B: log1p(Rainfall)
    ax = axes[0, 1]
    ax.hist(rain_log, bins=45, color="#3182ce", edgecolor="white", linewidth=0.4)
    thresh = np.log1p(1.0)
    ax.axvline(thresh, color="#c53030", linestyle="--", linewidth=1.6)
    ax.annotate(
        "1.0 mm threshold\n(RainToday = Yes > 1.0)",
        xy=(thresh, ax.get_ylim()[1] * 0.68),
        xytext=(thresh + 0.45, ax.get_ylim()[1] * 0.72),
        fontsize=8.5, fontweight="bold", color="#9b2c2c",
        arrowprops={"arrowstyle": "->", "color": "#c53030", "lw": 1.1},
    )
    ax.set_title("B. Rainfall — log1p(x) Transform", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("log1p(Rainfall)")
    ax.set_ylabel("Count")
    ax.text(
        0.96, 0.92,
        f"Post-transform skew: {rain_log.skew():.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=box_style,
    )

    # Panel C: Evaporation raw scale (log-y so the 145.0 mm tail remains visible)
    ax = axes[1, 0]
    ax.hist(evap, bins=60, color="#dd6b20", edgecolor="white", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_title("C. Evaporation — Raw Scale (Log Y-Axis)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Evaporation (mm)")
    ax.set_ylabel("Count (log scale)")
    ax.text(
        0.96, 0.92,
        f"Skew: {evap.skew():.2f}\nMedian: {evap.median():.1f} mm\n"
        f"99th pct: {evap.quantile(0.99):.1f} mm\nMax: {evap.max():.1f} mm",
        transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=box_style,
    )

    # Panel D: log1p(Evaporation) with KDE overlay
    ax = axes[1, 1]
    sns.histplot(evap_log, bins=45, kde=True, color="#dd6b20", edgecolor="white",
                 linewidth=0.4, line_kws={"color": "#9c4221", "lw": 2}, ax=ax)
    ax.set_title("D. Evaporation — log1p(x) Transform", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("log1p(Evaporation)")
    ax.set_ylabel("Count")
    ax.text(
        0.96, 0.92,
        f"Post-transform skew: {evap_log.skew():.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9, bbox=box_style,
    )

    fig.suptitle(
        "Heavy Right-Skew in Precipitation & Evaporation and Effect of log1p(x)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_predictive_signals(df: pd.DataFrame, out_path: Path) -> None:
    """Plot a 2x2 summary of feature distributions, correlations, and opposite seasonality."""
    df_valid = df.dropna(subset=["RainTomorrow"]).copy()
    df_valid["target"] = (df_valid["RainTomorrow"] == "Yes").astype(int)
    df_valid["HumidityDiff"] = df_valid["Humidity3pm"] - df_valid["Humidity9am"]
    df_valid["Month"] = df_valid["Date"].dt.month

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8))
    palette = {"No": "#4a5568", "Yes": "#2b6cb0"}

    # Panel A: Humidity3pm separation
    ax = axes[0, 0]
    for label, color in palette.items():
        sub = df_valid.loc[df_valid["RainTomorrow"] == label, "Humidity3pm"].dropna()
        sns.kdeplot(sub, ax=ax, color=color, fill=True, alpha=0.28, linewidth=2,
                    label=f"RainTomorrow = {label} (med {sub.median():.0f}%)")
        ax.axvline(sub.median(), color=color, linestyle="--", linewidth=1.4)
    ax.set_title("A. Afternoon Humidity Separation (Humidity3pm)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Humidity at 3pm (%)")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 0.0255)
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel B: Sunshine separation
    ax = axes[0, 1]
    for label, color in palette.items():
        sub = df_valid.loc[df_valid["RainTomorrow"] == label, "Sunshine"].dropna()
        sns.kdeplot(sub, ax=ax, color=color, fill=True, alpha=0.28, linewidth=2,
                    label=f"RainTomorrow = {label} (med {sub.median():.1f}h)")
        ax.axvline(sub.median(), color=color, linestyle="--", linewidth=1.4)
    ax.set_title("B. Sunshine Duration Separation (48.0% Missing Overall)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Sunshine (hours)")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 0.205)
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)

    # Panel C: Top 10 numeric correlations with RainTomorrow
    ax = axes[1, 0]
    num_cols = df_valid.select_dtypes(include=[np.number]).columns.drop(["target", "Month"])
    corrs = df_valid[num_cols].corrwith(df_valid["target"])
    top10 = corrs.reindex(corrs.abs().sort_values(ascending=False).head(10).index).sort_values()
    miss_rates = df.isna().mean() * 100
    bar_colors = ["#c53030" if v < 0 else "#2b6cb0" for v in top10.values]

    labels = [
        f"{c} ({miss_rates[c]:.0f}% NaN)" if c in miss_rates and miss_rates[c] > 10 else c
        for c in top10.index
    ]
    ax.barh(labels, top10.values, color=bar_colors, height=0.68)
    ax.axvline(0, color="#2d3748", linewidth=1.0)
    for y_idx, val in enumerate(top10.values):
        offset = 0.015 if val >= 0 else -0.015
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, y_idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax.set_xlim(-0.56, 0.56)
    ax.set_title("C. Top 10 Linear Correlations with RainTomorrow", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Pearson Correlation (r)")

    # Panel D: Opposite seasonality across Australian climates
    ax = axes[1, 1]
    loc_styles = [
        ("Darwin", "#dd6b20", "-o", "Darwin (Tropical Monsoon)"),
        ("Perth", "#2b6cb0", "-s", "Perth (Mediterranean Winter)"),
        ("Sydney", "#2f855a", "-^", "Sydney (Temperate Coastal)"),
    ]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for loc, color, marker, label in loc_styles:
        m_rate = (df_valid[df_valid["Location"] == loc].groupby("Month")["target"].mean() * 100)
        ax.plot(m_rate.index, m_rate.values, marker, color=color, linewidth=2, markersize=5.5, label=label)

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names)
    ax.set_ylim(-2, 72)
    ax.set_title("D. Opposite Regional Seasonality (Location × Month)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("RainTomorrow = 'Yes' Rate (%)")
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)

    fig.suptitle(
        "Key Predictive Signals and Regional Seasonality in weatherAUS.csv",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run the EDA workflow and write all six figures to figures/."""
    sns.set_theme(style="whitegrid", context="notebook")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_weather_data(DATA_PATH)

    plot_missingness_heatmap(df, FIG_DIR / "fig2_1_missingness_heatmap.png")
    plot_monthly_timeline(df, FIG_DIR / "fig2_2_monthly_timeline.png")
    plot_gap_safe_lag_diagram(df, FIG_DIR / "fig2_2b_gap_safe_lag.png")
    plot_station_rain_rates(df, FIG_DIR / "fig2_3_station_rain_rates.png")
    plot_skew_distributions(df, FIG_DIR / "fig2_4_skew_distributions.png")
    plot_predictive_signals(df, FIG_DIR / "fig2_5_predictive_signals.png")

    complete_cases = len(df.dropna())
    rain = df["Rainfall"].dropna()
    evap = df["Evaporation"].dropna()
    print(f"Loaded {len(df):,} rows x {df.shape[1]} cols across {df['Location'].nunique()} stations.")
    print(f"Complete cases (dropna): {complete_cases:,} ({complete_cases / len(df) * 100:.2f}%).")
    print(f"Rainfall: zero={(rain == 0).mean() * 100:.2f}%, raw skew={rain.skew():.2f}, log1p skew={np.log1p(rain).skew():.2f}")
    print(f"Evaporation: raw skew={evap.skew():.2f}, log1p skew={np.log1p(evap).skew():.2f}")
    print("Saved all 6 EDA figures to figures/.")


if __name__ == "__main__":
    main()
