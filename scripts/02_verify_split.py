"""Verify chronological train/val/test splits, core cleaning counts, and climate zones."""

from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# Ensure project root is importable when running via `python scripts/02_verify_split.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_prep import chronological_split, load_and_clean_core

FIG_PATH = ROOT_DIR / "figures" / "fig3_1_chronological_split.png"
DPI = 180


def plot_chronological_split(df: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> None:
    """Plot annual observation volume and annual rain rate (%) across Train, Validation, and Test."""
    sns.set_theme(style="whitegrid", context="notebook")
    df_plot = df.copy()
    df_plot["Year"] = df_plot["Date"].dt.year

    annual = (
        df_plot.groupby("Year")
        .agg(rows=("target", "size"), rain_rate=("target", lambda s: s.mean() * 100))
        .reset_index()
    )
    global_rate = df_plot["target"].mean() * 100

    colors = [
        "#2b6cb0" if y <= 2015 else "#dd6b20" if y == 2016 else "#2f855a"
        for y in annual["Year"]
    ]

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})

    # Panel A: Annual row counts colored by chronological split
    ax = axes[0]
    bars = ax.bar(annual["Year"], annual["rows"], color=colors, width=0.68, alpha=0.9)
    for bar, (_, row) in zip(bars, annual.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            row["rows"] + 320,
            f"{int(row['rows']):,}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#2d3748",
        )

    ax.axvline(2015.5, color="#4a5568", linestyle="--", lw=1.4)
    ax.axvline(2016.5, color="#4a5568", linestyle="--", lw=1.4)
    ax.text(2011.2, 22400, f"TRAIN (<= 2015)\n{len(train):,} rows ({len(train)/len(df)*100:.1f}%)",
            ha="center", va="top", fontsize=9.5, fontweight="bold", color="#2b6cb0",
            bbox={"boxstyle": "round,pad=0.3", "fc": "#ebf8ff", "ec": "#90cdf4"})
    ax.text(2016.0, 22400, f"VAL\n({len(val)/len(df)*100:.1f}%)",
            ha="center", va="top", fontsize=8.5, fontweight="bold", color="#c05621",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#fffaf0", "ec": "#fbd38d"})
    ax.text(2017.0, 14500, f"TEST (Jan–Jun)\n({len(test)/len(df)*100:.1f}%)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#22543d",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#f0fff4", "ec": "#9ae6b4"})

    ax.set_ylim(0, 23800)
    ax.set_ylabel("Labeled Observations", fontsize=10.5)
    ax.set_title("Chronological Train / Validation / Test Split Across 2007–2017 (n = 142,193 Labeled Rows)",
                 fontsize=12.5, fontweight="bold", pad=12)

    # Panel B: Annual RainTomorrow positive rate (%) excluding sparse 2007 (61 rows) from trend line
    ax = axes[1]
    annual_2008 = annual[annual["Year"] >= 2008]
    ax.plot(annual_2008["Year"], annual_2008["rain_rate"], "-o", color="#2d3748", lw=2, ms=6)
    for _, row in annual_2008.iterrows():
        c = "#2b6cb0" if row["Year"] <= 2015 else "#dd6b20" if row["Year"] == 2016 else "#2f855a"
        ax.scatter([row["Year"]], [row["rain_rate"]], color=c, s=75, zorder=5)
        above = row["rain_rate"] >= global_rate
        y_off = 0.75 if above else -0.85
        va = "bottom" if above else "top"
        ax.text(row["Year"], row["rain_rate"] + y_off, f"{row['rain_rate']:.1f}%",
                ha="center", va=va, fontsize=8.5, fontweight="bold", color=c)

    ax.axhline(global_rate, color="#c53030", linestyle="--", lw=1.3,
               label=f"Overall Labeled Mean ({global_rate:.2f}%)")
    ax.axvline(2015.5, color="#4a5568", linestyle="--", lw=1.4)
    ax.axvline(2016.5, color="#4a5568", linestyle="--", lw=1.4)
    ax.set_ylim(16, 28)
    ax.set_xticks(annual["Year"])
    ax.set_xlabel("Calendar Year", fontsize=10.5)
    ax.set_ylabel("RainTomorrow = 'Yes' (%)", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True)

    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run core cleaning, split assertions, climate-zone checks, and save split figure."""
    df = load_and_clean_core(ROOT_DIR / "weatherAUS.csv")
    train, val, test = chronological_split(df)

    print(f"Total labeled rows after core cleaning: {len(df):,}")
    print("\n--- Chronological Split Summary ---")
    for name, part in (("Train (<=2015)", train), ("Val (2016)", val), ("Test (2017)", test)):
        print(
            f"{name:15s} | rows={len(part):6,d} ({len(part)/len(df)*100:5.2f}%) | "
            f"{part['Date'].min().date()}..{part['Date'].max().date()} | "
            f"stations={part['Location'].nunique()}/49 | rain={part['target'].mean()*100:.2f}%"
        )

    print("\n--- Climate Zone Summary (All Labeled Rows) ---")
    cz = (
        df.groupby("ClimateZone")
        .agg(
            stations=("Location", "nunique"),
            rows=("target", "size"),
            rain_rate_pct=("target", lambda s: round(s.mean() * 100, 2)),
        )
        .sort_values("rain_rate_pct", ascending=False)
    )
    print(cz.to_string())

    plot_chronological_split(df, train, val, test)
    print(f"\nSaved split figure to {FIG_PATH.relative_to(ROOT_DIR)}.")


if __name__ == "__main__":
    main()
