"""Model-agnostic data loading, core anomaly cleaning, and chronological splitting.

Keeps predictor missingness intact so tree models can leverage native NaNs while
linear baselines fit imputers and scalers strictly inside the training split.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Group all 49 BOM stations into 4 macro-climate regimes for regional evaluation
CLIMATE_ZONES: dict[str, str] = {
    # Arid / Semi-Arid interior (7 stations)
    "AliceSprings": "Arid / Semi-Arid",
    "Cobar": "Arid / Semi-Arid",
    "Mildura": "Arid / Semi-Arid",
    "Moree": "Arid / Semi-Arid",
    "SalmonGums": "Arid / Semi-Arid",
    "Uluru": "Arid / Semi-Arid",
    "Woomera": "Arid / Semi-Arid",
    # Tropical / Subtropical north & northeast (6 stations)
    "Brisbane": "Tropical / Subtropical",
    "Cairns": "Tropical / Subtropical",
    "Darwin": "Tropical / Subtropical",
    "GoldCoast": "Tropical / Subtropical",
    "Katherine": "Tropical / Subtropical",
    "Townsville": "Tropical / Subtropical",
    # Temperate Coastal (20 stations)
    "Adelaide": "Temperate Coastal",
    "Albany": "Temperate Coastal",
    "CoffsHarbour": "Temperate Coastal",
    "Dartmoor": "Temperate Coastal",
    "Hobart": "Temperate Coastal",
    "Melbourne": "Temperate Coastal",
    "MelbourneAirport": "Temperate Coastal",
    "MountGambier": "Temperate Coastal",
    "Newcastle": "Temperate Coastal",
    "NorahHead": "Temperate Coastal",
    "NorfolkIsland": "Temperate Coastal",
    "Perth": "Temperate Coastal",
    "PerthAirport": "Temperate Coastal",
    "Portland": "Temperate Coastal",
    "Sydney": "Temperate Coastal",
    "SydneyAirport": "Temperate Coastal",
    "Walpole": "Temperate Coastal",
    "Williamtown": "Temperate Coastal",
    "Witchcliffe": "Temperate Coastal",
    "Wollongong": "Temperate Coastal",
    # Temperate Inland & Tablelands (16 stations)
    "Albury": "Temperate Inland",
    "BadgerysCreek": "Temperate Inland",
    "Ballarat": "Temperate Inland",
    "Bendigo": "Temperate Inland",
    "Canberra": "Temperate Inland",
    "Launceston": "Temperate Inland",
    "MountGinini": "Temperate Inland",
    "Nhil": "Temperate Inland",
    "Nuriootpa": "Temperate Inland",
    "PearceRAAF": "Temperate Inland",
    "Penrith": "Temperate Inland",
    "Richmond": "Temperate Inland",
    "Sale": "Temperate Inland",
    "Tuggeranong": "Temperate Inland",
    "WaggaWagga": "Temperate Inland",
    "Watsonia": "Temperate Inland",
}


def load_and_clean_core(path: str | Path = "weatherAUS.csv") -> pd.DataFrame:
    """Load weatherAUS.csv, filter labeled targets, and clean unambiguous sensor anomalies."""
    df = pd.read_csv(path, parse_dates=["Date"])
    assert "RISK_MM" not in df.columns, "Unexpected future-leaking column RISK_MM"

    # Drop rows with unlabeled target; never impute ground-truth labels
    df = df.dropna(subset=["RainTomorrow"]).copy()
    df["target"] = (df["RainTomorrow"] == "Yes").astype("int8")

    # Preserve WMO code 9 ('sky obscured') as an indicator before mapping to NaN
    for col in ("Cloud9am", "Cloud3pm"):
        df[f"{col}_is_obscured"] = (df[col] == 9).astype("int8")
        df.loc[df[col] == 9, col] = np.nan

    # Map physically implausible 0% surface humidity readings to NaN
    for col in ("Humidity9am", "Humidity3pm"):
        df.loc[df[col] == 0, col] = np.nan

    # Attach regional climate regime and verify complete station coverage
    df["ClimateZone"] = df["Location"].map(CLIMATE_ZONES)
    unmapped = df.loc[df["ClimateZone"].isna(), "Location"].unique().tolist()
    assert not unmapped, f"Unmapped stations found: {unmapped}"

    return df.sort_values(["Location", "Date"]).reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    train_end: str = "2015-12-31",
    val_end: str = "2016-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split labeled observations strictly by calendar date into Train, Val, and Test."""
    train_cutoff = pd.Timestamp(train_end)
    val_cutoff = pd.Timestamp(val_end)

    train = df[df["Date"] <= train_cutoff].copy()
    val = df[(df["Date"] > train_cutoff) & (df["Date"] <= val_cutoff)].copy()
    test = df[df["Date"] > val_cutoff].copy()

    # Enforce strict temporal ordering, completeness, and full station representation
    assert train["Date"].max() < val["Date"].min(), "Train and Val dates overlap!"
    assert val["Date"].max() < test["Date"].min(), "Val and Test dates overlap!"
    assert len(train) + len(val) + len(test) == len(df), "Split row counts do not sum to total!"
    for name, part in (("Train", train), ("Val", val), ("Test", test)):
        assert part["Location"].nunique() == 49, f"{name} missing stations ({part['Location'].nunique()}/49)"

    return train, val, test
