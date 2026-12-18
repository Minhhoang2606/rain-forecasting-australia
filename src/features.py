"""Causal meteorological, temporal, and spatial feature builders and Train-fit transformers.

Separates model-agnostic domain features (intra-day deltas, Method A gap-safe
calendar lags/rolling stats, same-day spatial neighbor signals) from linear-only
representations (log1p hurdle transforms, station-aware imputation, and interactions).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder

from src.data_prep import CLIMATE_ZONES

# 16-point compass angles in degrees (clockwise from North = 0)
COMPASS_DEGREES: dict[str, float] = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
    "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
    "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
    "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}

# Approximate coordinates (lat, lon) for all 49 Australian BOM stations
STATION_COORDS: dict[str, tuple[float, float]] = {
    "Adelaide": (-34.93, 138.60),
    "Albany": (-35.02, 117.88),
    "Albury": (-36.07, 146.92),
    "AliceSprings": (-23.70, 133.88),
    "BadgerysCreek": (-33.88, 150.74),
    "Ballarat": (-37.56, 143.85),
    "Bendigo": (-36.76, 144.28),
    "Brisbane": (-27.47, 153.03),
    "Cairns": (-16.92, 145.77),
    "Canberra": (-35.28, 149.13),
    "Cobar": (-31.50, 145.84),
    "CoffsHarbour": (-30.30, 153.12),
    "Dartmoor": (-37.92, 141.27),
    "Darwin": (-12.46, 130.84),
    "GoldCoast": (-28.00, 153.43),
    "Hobart": (-42.88, 147.33),
    "Katherine": (-14.47, 132.26),
    "Launceston": (-41.43, 147.14),
    "Melbourne": (-37.81, 144.96),
    "MelbourneAirport": (-37.67, 144.84),
    "Mildura": (-34.18, 142.16),
    "Moree": (-29.46, 149.84),
    "MountGambier": (-37.83, 140.78),
    "MountGinini": (-35.53, 148.77),
    "Newcastle": (-32.93, 151.78),
    "Nhil": (-36.33, 141.65),
    "NorahHead": (-33.28, 151.57),
    "NorfolkIsland": (-29.04, 167.95),
    "Nuriootpa": (-34.47, 138.99),
    "PearceRAAF": (-31.67, 116.01),
    "Penrith": (-33.75, 150.70),
    "Perth": (-31.95, 115.86),
    "PerthAirport": (-31.94, 115.97),
    "Portland": (-38.34, 141.60),
    "Richmond": (-33.60, 150.75),
    "Sale": (-38.11, 147.07),
    "SalmonGums": (-32.98, 121.64),
    "Sydney": (-33.87, 151.21),
    "SydneyAirport": (-33.95, 151.18),
    "Townsville": (-19.26, 146.82),
    "Tuggeranong": (-35.42, 149.09),
    "Uluru": (-25.34, 131.04),
    "WaggaWagga": (-35.12, 147.37),
    "Walpole": (-34.98, 116.73),
    "Watsonia": (-37.71, 145.08),
    "Williamtown": (-32.79, 151.84),
    "Witchcliffe": (-34.03, 115.10),
    "Wollongong": (-34.42, 150.89),
    "Woomera": (-31.20, 136.83),
}
assert set(STATION_COORDS) == set(CLIMATE_ZONES), "Station coordinates mismatch CLIMATE_ZONES"


def add_wind_vectors(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 16-point compass wind strings into cyclical (sin, cos) and (u, v) wind vectors."""
    out = df.copy()
    pairs = [
        ("WindGustDir", "WindGustSpeed"),
        ("WindDir9am", "WindSpeed9am"),
        ("WindDir3pm", "WindSpeed3pm"),
    ]
    for dir_col, spd_col in pairs:
        deg = out[dir_col].map(COMPASS_DEGREES)
        rad = np.deg2rad(deg)
        sin_val = np.sin(rad)
        cos_val = np.cos(rad)
        out[f"{dir_col}_sin"] = sin_val
        out[f"{dir_col}_cos"] = cos_val
        out[f"{dir_col}_u"] = out[spd_col] * sin_val
        out[f"{dir_col}_v"] = out[spd_col] * cos_val
    return out


def add_intraday_and_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Add intra-day synoptic deltas, dew-point proxy, and cyclical day-of-year features."""
    out = df.copy()
    out["PressureDiff"] = out["Pressure3pm"] - out["Pressure9am"]
    out["HumidityDiff"] = out["Humidity3pm"] - out["Humidity9am"]
    out["TempDiff"] = out["Temp3pm"] - out["Temp9am"]
    out["TempRange"] = out["MaxTemp"] - out["MinTemp"]
    out["WindSpeedDiff"] = out["WindSpeed3pm"] - out["WindSpeed9am"]
    out["CloudDiff"] = out["Cloud3pm"] - out["Cloud9am"]
    out["DewPointProxy3pm"] = out["Temp3pm"] - (100.0 - out["Humidity3pm"]) / 5.0

    doy = out["Date"].dt.dayofyear
    out["Month"] = out["Date"].dt.month.astype("int8")
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    return out


def add_gap_safe_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Method A calendar-checked lags (Date.diff(k) == k) and 3-day rolling stats."""
    out = df.sort_values(["Location", "Date"]).copy()
    grp = out.groupby("Location", sort=False)

    # Calendar gap masks prevent cross-month shifting across missing calendar blocks
    is_lag1 = grp["Date"].diff(1).dt.days == 1
    is_lag2 = grp["Date"].diff(2).dt.days == 2

    for col in ("Pressure3pm", "Humidity3pm", "Rainfall", "Sunshine", "MaxTemp", "WindGustSpeed"):
        out[f"{col}_lag1"] = grp[col].shift(1).where(is_lag1)

    for col in ("Pressure3pm", "Rainfall"):
        out[f"{col}_lag2"] = grp[col].shift(2).where(is_lag2)

    out["Pressure3pm_delta1d"] = out["Pressure3pm"] - out["Pressure3pm_lag1"]
    out["Humidity3pm_delta1d"] = out["Humidity3pm"] - out["Humidity3pm_lag1"]

    # Calendar-aware 3-day rolling summaries per station (no synthetic rows inserted)
    roll_parts = []
    for _, st in out.groupby("Location", sort=False):
        r = st.rolling("3D", on="Date", min_periods=2)
        st_roll = pd.DataFrame({
            "Rainfall_roll3d_sum": r["Rainfall"].sum().to_numpy(),
            "Humidity3pm_roll3d_mean": r["Humidity3pm"].mean().to_numpy(),
            "Pressure3pm_roll3d_mean": r["Pressure3pm"].mean().to_numpy(),
        }, index=st.index)
        roll_parts.append(st_roll)

    roll_df = pd.concat(roll_parts).sort_index()
    for col in roll_df.columns:
        out[col] = roll_df[col]
    return out


def _haversine_km_matrix(stations: list[str]) -> np.ndarray:
    """Compute pairwise great-circle distance matrix (km) across all stations."""
    coords = np.deg2rad(np.array([STATION_COORDS[s] for s in stations]))
    lat = coords[:, 0:1]
    lon = coords[:, 1:2]
    dlat = lat - lat.T
    dlon = lon - lon.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def add_spatial_neighbor_features(df: pd.DataFrame, k_neighbors: int = 3) -> pd.DataFrame:
    """Attach station coordinates and same-day IDW neighbor averages across k nearest stations."""
    out = df.copy()
    out["Latitude"] = out["Location"].map(lambda s: STATION_COORDS[s][0])
    out["Longitude"] = out["Location"].map(lambda s: STATION_COORDS[s][1])

    stations = sorted(STATION_COORDS.keys())
    dist = _haversine_km_matrix(stations)
    n_st = len(stations)

    # Inverse-distance weight matrix over nearest k other stations (self weight = 0)
    W = np.zeros((n_st, n_st), dtype=float)
    for j in range(n_st):
        order = np.argsort(dist[j])
        others = [idx for idx in order if idx != j][:k_neighbors]
        weights = 1.0 / np.maximum(dist[j, others], 5.0)
        W[others, j] = weights

    out["_rain_today_num"] = out["RainToday"].map({"No": 0.0, "Yes": 1.0})
    neighbor_sources = [
        ("Humidity3pm", "nbr_Humidity3pm"),
        ("Pressure3pm", "nbr_Pressure3pm"),
        ("PressureDiff", "nbr_PressureDiff"),
        ("Rainfall", "nbr_Rainfall"),
        ("Sunshine", "nbr_Sunshine"),
        ("_rain_today_num", "nbr_RainToday_rate"),
    ]

    # Vectorized matrix multiplication over Date x Station pivots avoids slow row-wise joins
    for src_col, dst_col in neighbor_sources:
        piv = out.pivot(index="Date", columns="Location", values=src_col).reindex(columns=stations)
        valid_mask = (~piv.isna()).to_numpy(dtype=float)
        vals_zero = piv.fillna(0.0).to_numpy(dtype=float)
        num = vals_zero @ W
        den = valid_mask @ W
        nbr_mat = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        nbr_series = pd.DataFrame(nbr_mat, index=piv.index, columns=stations).stack(future_stack=True)
        nbr_series.name = dst_col
        out[dst_col] = out.set_index(["Date", "Location"]).index.map(nbr_series).to_numpy()

    return out.drop(columns=["_rain_today_num"])


def add_linear_hurdle_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """Add log1p compression and HasAnyRain hurdle flags for skewed rainfall/evaporation."""
    out = df.copy()
    out["HasAnyRain"] = (out["Rainfall"] > 0).astype("float64")
    out.loc[out["Rainfall"].isna(), "HasAnyRain"] = np.nan

    for src, dst in [
        ("Rainfall", "Rainfall_log1p"),
        ("Evaporation", "Evaporation_log1p"),
        ("Rainfall_lag1", "Rainfall_lag1_log1p"),
        ("Rainfall_lag2", "Rainfall_lag2_log1p"),
        ("Rainfall_roll3d_sum", "Rainfall_roll3d_log1p"),
    ]:
        if src in out.columns:
            out[dst] = np.log1p(np.clip(out[src], 0.0, None))
    return out


class StationMedianImputer(BaseEstimator, TransformerMixin):
    """Train-only numeric imputer using (Location, Month) -> Location -> global Train medians."""

    def __init__(self, num_cols: list[str], use_month: bool = False, min_miss_for_flag: float = 0.01):
        self.num_cols = num_cols
        self.use_month = use_month
        self.min_miss_for_flag = min_miss_for_flag

    def fit(self, X: pd.DataFrame, y=None):
        """Learn hierarchical Train medians and identify columns needing missingness flags."""
        self.global_medians_ = X[self.num_cols].median()
        self.loc_medians_ = X.groupby("Location")[self.num_cols].median()
        self.has_month_ = self.use_month and ("Month" in X.columns)
        if self.has_month_:
            self.loc_month_medians_ = X.groupby(["Location", "Month"])[self.num_cols].median()

        miss_rates = X[self.num_cols].isna().mean()
        self.indicator_cols_ = miss_rates[miss_rates >= self.min_miss_for_flag].index.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Impute numeric columns hierarchically and append binary missingness indicators."""
        num_df = X[self.num_cols].copy()
        flags = num_df[self.indicator_cols_].isna().astype("float64").to_numpy()

        if self.has_month_:
            lm_idx = pd.MultiIndex.from_frame(X[["Location", "Month"]])
            lm_fill = self.loc_month_medians_.reindex(lm_idx).set_axis(num_df.index)
            num_df = num_df.fillna(lm_fill)

        loc_fill = self.loc_medians_.reindex(X["Location"]).set_axis(num_df.index)
        num_df = num_df.fillna(loc_fill).fillna(self.global_medians_)
        return np.hstack([num_df.to_numpy(dtype=float), flags])


class LinearInteractionEncoder(BaseEstimator, TransformerMixin):
    """Build Location x Season and Location x WindDir3pm interaction columns for linear models."""

    def __init__(self, include_season: bool = True, include_wind: bool = True):
        self.include_season = include_season
        self.include_wind = include_wind

    def fit(self, X: pd.DataFrame, y=None):
        """Freeze Location categories and Train-only wind vector scales."""
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.ohe_.fit(X[["Location"]])
        self.wind_stds_: dict[str, float] = {}
        if self.include_wind and {"WindDir3pm_u", "WindDir3pm_v"}.issubset(X.columns):
            for col in ("WindDir3pm_u", "WindDir3pm_v"):
                vals = X[col].fillna(0.0).to_numpy()
                self.wind_stds_[col] = float(np.nanstd(vals)) or 1.0
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Multiply one-hot Location indicators by cyclical Season and frozen-scaled 3pm wind components."""
        loc_mat = self.ohe_.transform(X[["Location"]])
        blocks = []
        if self.include_season and {"doy_sin", "doy_cos"}.issubset(X.columns):
            for col in ("doy_sin", "doy_cos"):
                v = X[col].fillna(0.0).to_numpy()[:, None]
                blocks.append(loc_mat * v)
        if self.include_wind and {"WindDir3pm_u", "WindDir3pm_v"}.issubset(X.columns):
            for col in ("WindDir3pm_u", "WindDir3pm_v"):
                vals = X[col].fillna(0.0).to_numpy()
                std = self.wind_stds_.get(col, 1.0)
                blocks.append(loc_mat * (vals / std)[:, None])
        return np.hstack(blocks) if blocks else np.empty((len(X), 0), dtype=float)
