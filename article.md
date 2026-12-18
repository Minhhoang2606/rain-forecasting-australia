# Forecasting Rain in Australia: A Spatio-Temporal Machine Learning Pipeline on `weatherAUS.csv`

> *Building a leakage-free next-day rainfall forecasting pipeline across 49 Australian weather stations—progressing from a meteorological Persistence baseline to calibrated Logistic Regression and Gradient Boosted Trees.*

---

## Progress Tracker

| Section | Topic | Code / Artifacts Needed | Status |
| :--- | :--- | :--- | :--- |
| **1** | Introduction & Problem Framing | Dataset schema verified | Done |
| **2** | Exploratory Data Analysis (EDA): Hidden Traps & Predictive Signal | [01_eda.py](scripts/01_eda.py) + 6 figures | Done |
| **3** | Experimental Design, Validation & Core Cleaning | [data_prep.py](src/data_prep.py), [metrics.py](src/metrics.py), [02_verify_split.py](scripts/02_verify_split.py) + 1 figure | Done |
| **4** | Baselines on Raw Cleaned Features | [03_baselines.py](scripts/03_baselines.py), [section4_baselines_val2016.csv](results/section4_baselines_val2016.csv) + 2 figures | Done |
| **5** | Feature Engineering & Model-Specific Preprocessing | [features.py](src/features.py), [04_feature_engineering.py](scripts/04_feature_engineering.py), [section5_ablation_val2016.csv](results/section5_ablation_val2016.csv) + 1 figure | Done |
| **6** | Model Selection, Tuning & Calibration | [05_model_tuning_calibration.py](scripts/05_model_tuning_calibration.py), [section6_model_selection_val2016.csv](results/section6_model_selection_val2016.csv) + 1 figure | Done |
| **7** | Final Evaluation, Regional Breakdown & Error Analysis | [06_final_test_evaluation.py](scripts/06_final_test_evaluation.py), [section7_test2017_leaderboard.csv](results/section7_test2017_leaderboard.csv) + 4 CSVs + 3 figures | Done |
| **8** | Limitations, Extensions & Key Takeaways | Complete synthesis, roadmap & reproducibility guide | Done |

---

## 1. Introduction & Problem Framing

### 1.1 Motivation & Forecasting Challenges

The Kaggle [**Rain in Australia**](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package/data) dataset (`weatherAUS.csv`) compiles nearly a decade of daily weather station observations from the Australian Bureau of Meteorology (BOM). Building a reliable next-day rainfall forecasting pipeline on this dataset requires addressing four core challenges inherent to real-world meteorological data:

1. **Temporal autocorrelation & synoptic continuity:** Weather fronts evolve over multiple days, requiring strict chronological validation so evaluation reflects genuine future forecasting rather than interpolation across adjacent dates.
2. **Heterogeneous station instrumentation:** Not every weather station carries sunshine, evaporation, or cloud sensors, meaning missingness is structured by location rather than random (`61.2%` of rows have at least one missing field).
3. **Regional climate diversity & class imbalance:** Rain occurs on `22.42%` of days overall, spanning arid inland deserts (`6.8%` at `Woomera`) to wet coastal and tropical stations (`36.5%` at `Portland`), requiring threshold-independent, calibrated, and regionally disaggregated evaluation.
4. **Model-dependent preprocessing:** Linear baselines and gradient-boosted trees have distinct requirements for missing values, feature scaling, skew, and interactions—so establishing clean raw-feature baselines first lets every engineered feature prove its value objectively.

This project designs an end-to-end, leakage-free pipeline from first principles—justifying every cleaning, feature engineering, and modeling choice against measurable validation gains.

### 1.2 Problem Framing & Dataset Overview

Given daily meteorological measurements on day $t$ at weather station $s$, the goal is to predict **`RainTomorrow`**: whether accumulated rainfall on day $t + 1$ exceeds **`1.0 mm`** (`"Yes"` vs. `"No"`).

Our verified copy of `weatherAUS.csv` contains **`145,460` rows × `23` columns** covering **`49` Australian stations** from **`2007-11-01` to `2017-06-25`**, with **`3,267` rows (`2.25%`)** missing the `RainTomorrow` label. Our loader verifies this 23-column schema and explicitly guards against any future-leaking columns on load.

**Table 1.1: `weatherAUS.csv` Schema Summary (`23` Columns)**

| Group | Columns | Type & Units / Values | Missing % |
| :--- | :--- | :--- | :--- |
| **Keys & Time** | `Date`, `Location` | `object` (`YYYY-MM-DD`, `49` stations) | `0.00%` |
| **Temperature** | `MinTemp`, `MaxTemp`, `Temp9am`, `Temp3pm` | `float64` (°C) | `0.87%` – `2.48%` |
| **Precipitation & Sky** | `Rainfall` (mm), `Evaporation` (mm), `Sunshine` (hrs), `Cloud9am`, `Cloud3pm` (oktas `0–8`, `9` = obscured), `RainToday` (`Yes`/`No` for `> 1.0 mm`) | `float64` / `object` | `2.24%` – `48.01%` |
| **Humidity & Pressure** | `Humidity9am`, `Humidity3pm` (%), `Pressure9am`, `Pressure3pm` (hPa) | `float64` | `1.82%` – `10.36%` |
| **Wind** | `WindGustDir`, `WindDir9am`, `WindDir3pm` (`16`-point compass), `WindGustSpeed`, `WindSpeed9am`, `WindSpeed3pm` (km/h) | `object` / `float64` | `1.21%` – `7.26%` |
| **Target** | `RainTomorrow` | `object` (`Yes`/`No`, next-day rain `> 1.0 mm`) | `2.25%` |

To inspect the raw station-day records cleanly, we load `weatherAUS.csv` with parsed dates, verify no future-leaking columns are present, and preview key columns across the first five rows:

```python
import pandas as pd

# Load daily station records with parsed dates and assert no target-leaking columns exist
df = pd.read_csv("weatherAUS.csv", parse_dates=["Date"])
assert "RISK_MM" not in df.columns, "Unexpected future-leaking column RISK_MM"

sample_cols = [
    "Date", "Location", "MinTemp", "MaxTemp", "Rainfall",
    "Sunshine", "Humidity3pm", "Pressure3pm", "RainToday", "RainTomorrow",
]
print(df[sample_cols].head(5).to_string(index=False))
```

**Table 1.2: First 5 Observations (`df.head()`, Selected Columns)**

| Date | Location | MinTemp | MaxTemp | Rainfall | Sunshine | Humidity3pm | Pressure3pm | RainToday | RainTomorrow |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `2008-12-01` | `Albury` | `13.4` | `22.9` | `0.6` | `NaN` | `22.0` | `1007.1` | `No` | `No` |
| `2008-12-02` | `Albury` | `7.4` | `25.1` | `0.0` | `NaN` | `25.0` | `1007.8` | `No` | `No` |
| `2008-12-03` | `Albury` | `12.9` | `25.7` | `0.0` | `NaN` | `30.0` | `1008.7` | `No` | `No` |
| `2008-12-04` | `Albury` | `9.2` | `28.0` | `0.0` | `NaN` | `16.0` | `1012.8` | `No` | `No` |
| `2008-12-05` | `Albury` | `17.5` | `32.3` | `1.0` | `NaN` | `33.0` | `1006.0` | `No` | `No` |

Even in the first five rows, two dataset characteristics stand out immediately: `Sunshine` is `NaN` across all rows at `Albury` (a preview of station-level missingness), and both `0.6 mm` and `1.0 mm` of `Rainfall` map to `RainToday = No` under the strict `> 1.0 mm` threshold.

### 1.3 Methodological Roadmap

1. **Audit first (Section 2):** Quantify station-level structural missingness, missing calendar months, regional rain-rate skew, and sensor quirks before making any modeling choices.
2. **Freeze validation & core cleaning (Section 3):** Drop unlabeled targets, clean unambiguous encoding/sensor artifacts, and enforce a chronological split (`<= 2015` train, `2016` validation, `2017` test) tracked via `PR-AUC`, `ROC-AUC`, `F1`/`MCC`, and `Brier Score`/`Log-Loss`.
3. **Benchmark raw features first (Section 4):** Evaluate **Persistence** (`RainTomorrow = RainToday`), a minimal-preprocessing **Logistic Regression** `Pipeline`, and a default **Gradient Boosted Tree** on the identical raw cleaned columns.
4. **Engineer features with controlled ablation (Section 5):** Separate model-agnostic meteorological features (gap-safe lags, intra-day deltas, seasonality) from model-specific transforms (linear vs. tree), keeping only features that improve `2016` validation.
5. **Tune, calibrate & dissect errors (Sections 6–7):** Compare tuned Logistic Regression against LightGBM, CatBoost, and XGBoost, calibrate probabilities, and evaluate the `2017` test set across climate zones and failure modes.

---

## 2. Exploratory Data Analysis (EDA) — Hidden Traps & Predictive Signal

Before writing a single preprocessing pipeline or fitting a model, we run a systematic data audit via [01_eda.py](scripts/01_eda.py) to answer two questions: *where can the data silently mislead a model*, and *where does the strongest meteorological signal actually live?*

### 2.1 Structural Missingness by Station

Missingness in `weatherAUS.csv` is severe, uneven, and—most importantly—**not missing at random**:

- Four informative variables are absent in roughly two-fifths to half of all records: **`Sunshine` (`48.01%`)**, **`Evaporation` (`43.17%`)**, **`Cloud3pm` (`40.81%`)**, and **`Cloud9am` (`38.42%`)**. Atmospheric pressure (`Pressure9am` / `Pressure3pm`) is missing in ~**`10.3%`** of rows, wind gust measurements in ~**`7.1%`**, and the target **`RainTomorrow`** in **`3,267` rows (`2.25%`)**.
- Grouping missingness by `Location` reveals why: entire weather stations simply lack specific instruments. **`19/49` stations** are `100%` missing `Sunshine`, **`16/49`** are `100%` missing `Evaporation`, **`12/49`** are `100%` missing `Cloud9am` and `Cloud3pm`, **`4/49`** (`MountGinini`, `Newcastle`, `Penrith`, `SalmonGums`) are `100%` missing `Pressure9am`, and **`2/49`** (`Albany`, `Newcastle`) are `100%` missing `WindGustSpeed`.
- Because those sensor gaps overlap imperfectly across stations, dropping every row with any missing field (`df.dropna()`) wipes out **`61.21%`** of the dataset—leaving only **`56,420` of `145,460` rows** and deleting whole climate regions outright.
- **Planned handling:**
  - *Target (`RainTomorrow`):* Drop the `3,267` unlabeled rows (`2.25%`)—never impute target labels.
  - *Predictors (preserve all 49 stations):* Avoid complete-case `dropna()`, and retain high-missingness columns (`Sunshine`, `Cloud9am`, `Cloud3pm`, `Evaporation`) since Section 2.5 shows several carry top predictive signal where recorded.
  - *Model-specific strategy:* Keep native `NaN`s for tree-based models; for Logistic Regression, impute strictly within the training split—starting with simple median/`"Missing"` imputation in Section 4's raw baseline, then evaluating hierarchical `(Location, Month)` imputation paired with explicit `<col>_is_missing` flags in Section 5.

![Station-by-feature missingness heatmap](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig2_1_missingness_heatmap.png)

### 2.2 Temporal Discontinuities & Uneven Station Coverage

Daily weather series are rarely unbroken grids, and `weatherAUS.csv` has three structural calendar gaps that directly affect temporal splitting and lag engineering:

- **Three completely absent calendar months:** Across **all 49 stations simultaneously**, zero observations exist for **`2011-04`**, **`2012-12`**, and **`2013-02`**, producing `29`–`32` day jumps across `46` stations (`143` gaps `> 1` day in total).
- **Uneven station histories & early ramp-up:** Coverage begins sparsely in late `2007` (`61` rows) and `2008` (`2,270` rows) before stabilizing around `2009`. Across stations, observation counts vary by more than 2×—from `1,578` rows (`Nhil`, `Katherine`, `Uluru`) up to `3,436` rows (`Canberra`).
- **Planned handling (calendar gaps & lag features):**
  - *What lag features are & the `.shift(1)` trap:* Lag features copy a station's recent history (e.g., yesterday's `Pressure3pm` or 3-day rolling `Rainfall`) onto today's row to capture approaching weather trends. Because `.shift(1)` shifts by *row position* rather than *calendar date*, applying it directly across `2011-04` would silently treat `2011-03-31` (31 days old) as yesterday's weather for `2011-05-01`.
  - *Action on the three missing months (`2011-04`, `2012-12`, `2013-02`):* We **leave the 89 absent days excluded**—never fabricating observations or target labels (`7–8` other Aprils, Decembers, and Februaries remain in the training set). When engineering $k$-day lag features in Section 5, we guard every shift directly against the calendar using `Date.diff(k).dt.days == k` (masking cross-gap shifts to `NaN` via `.where()`), and use calendar-aware `.rolling("3D", on="Date")` for rolling windows—requiring zero synthetic rows.
  - *Split safety:* All `143` multi-day gaps occur inside the `<= 2015` training period; both `2016` (Validation) and `2017` (Test) have **`0` calendar gaps** (`max_gap = 1` day across all 49 stations).

![Monthly observation timeline](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig2_2_monthly_timeline.png)

To make the calendar-gap trap concrete, the figure below contrasts naive `.shift(1)` against a date-checked `.shift(1)` on real `Sydney` observations around `2011-04` (`2011-03-28` to `2011-05-05`), implemented in four lines per station:

```python
# Guard k-day shifts using calendar Date differences so missing months yield honest NaNs
station = station.sort_values("Date")
is_prev_day = station["Date"].diff(1).dt.days == 1
station["Pressure3pm_lag1"] = station["Pressure3pm"].shift(1).where(is_prev_day)
```

![Naive shift(1) vs. date-checked lag calculation on Sydney Pressure3pm](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig2_2b_gap_safe_lag.png)

### 2.3 Class Imbalance, Regional Heterogeneity & Target Threshold

Across the `142,193` labeled rows, **`RainTomorrow == "Yes"` occurs in `22.42%`** (`31,877` Yes vs. `110,316` No). That headline figure conceals two critical properties of the target:

1. **A >5× climate spread across Australia:** Arid inland stations rarely exceed `1.0 mm` (`Woomera`: **`6.8%`**, `Uluru`: **`7.6%`**, `AliceSprings`: **`8.1%`**), whereas southern coastal and tropical stations rain more than five times as often (`Portland`: **`36.5%`**, `Walpole`: **`33.7%`**, `Cairns`: **`31.8%`**). A single global accuracy score (`77.58%` for predicting always `"No"`) hides poor recall or miscalibration across individual climate zones.
2. **Trace rainfall falls on the `"No"` side of `1.0 mm`:** Exactly **`19,239` rows** record positive drizzle (`0 < Rainfall <= 1.0 mm`) yet are labeled `"No"` under the strict `> 1.0 mm` threshold (`RainToday == "Yes"` begins at `1.1 mm`). Borderline `0.5`–`1.5 mm` events are therefore an expected source of irreducible classification noise.

![RainTomorrow positive rate by station](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig2_3_station_rain_rates.png)

### 2.4 Measurement Quirks & Distributional Skew

Inspection of physical bounds, WMO codes, and feature distributions surfaces several minor anomalies alongside extreme skew in precipitation-related columns:

**Table 2.1: Data Quality & Distributional Findings (`weatherAUS.csv`)**

| Check / Feature | Observed Finding | Count / Metric | Planned Handling |
| :--- | :--- | :--- | :--- |
| **`Temp3pm` vs. `MinTemp`/`MaxTemp`** | `Temp3pm < MinTemp` (`1,216` rows); `Temp3pm > MaxTemp` (`39` rows) | `1,255` rows | Keep (valid artifact of BOM `MinTemp` to 9am vs. `MaxTemp` from 9am windows) |
| **`Cloud9am` / `Cloud3pm == 9`** | WMO code `9` = *"sky obscured"*, not `9/8` oktas (`0–8`) | `3` rows (`2` at 9am, `1` at 3pm) | Map `9` → `NaN` + `is_obscured` flag (Section 3) |
| **`Humidity == 0%`** | Physically implausible surface `0%` relative humidity | `5` rows (`1` at 9am, `4` at 3pm) | Map `0` → `NaN` (Section 3) |
| **`WindSpeed > WindGustSpeed`** | Snapshot 10-min mean exceeds daily max gust | `6` rows (`3` at 9am, `3` at 3pm) | Flag or leave for tree robustness; minor sensor artifact |
| **`Rainfall` & `Evaporation` skew** | Heavy right-skew with extreme storm/evap tails | `Rainfall` skew `9.84` (max `371.0 mm`); `Evaporation` skew `3.76` (max `145.0 mm`) | `log1p` for linear models (Section 5); raw scale for trees |
| **Compass wind directions** | `WindGustDir`, `WindDir9am`, `WindDir3pm` encoded as `16`-point strings | `16` categories | One-hot baseline (Section 4); `(sin, cos)` / `(u, v)` vectors (Section 5) |

Both precipitation and evaporation exhibit strong right-skew on their raw millimeter scales: **`64.05%`** of `Rainfall` entries are `0.0 mm` while rare storm days reach `371.0 mm` (skew `9.84`), and `Evaporation` stretches to `145.0 mm` against a `4.8 mm` median (skew `3.76`).

To tame this skew without losing zeros, we use **`log1p(x)`**, defined as $\operatorname{log1p}(x) = \ln(1 + x)$:

- **Why the `+ 1` is required:** Plain $\ln(x)$ is undefined at `0` ($\ln(0) = -\infty$), which breaks on the `64.05%` zero-rain days. Adding `1` keeps zeros mapped cleanly to `0` ($\ln(1 + 0) = 0$) while preserving numerical precision for small drizzle values.
- **Why it matters for linear models:** A linear model like Logistic Regression applies a single constant weight $\beta$ to every millimeter of rain, forcing `0 → 10 mm` (dry day vs. steady rain) and `200 → 210 mm` (both extreme storms) to shift log-odds equally—allowing rare `200–371 mm` storms to pull the fitted slope out of shape. Under $\ln(1 + x)$, values map as `0 mm → 0.00`, `1 mm → 0.69`, `10 mm → 2.40`, `100 mm → 4.62`, and `371 mm → 5.92`, stretching informative light-to-moderate differences while compressing extreme tails (reducing `Rainfall` skew from `9.84` to `2.04` and `Evaporation` skew from `3.76` to `-0.18`).
- **Why trees do not need it:** Decision trees and gradient-boosted trees only evaluate rank-ordered thresholds ($x > c$), so any strictly increasing transformation leaves their splits unchanged. Accordingly, we keep raw scales for tree models and reserve `log1p` as a linear-model transform in Section 5.
- **Why `log1p(Rainfall)` still shows skew (`2.04`):** Because `64.05%` of values sit at a single zero point mass, no monotonic transform can eliminate overall skew; among **positive rain days (`Rainfall > 0`, `35.95%`)**, `log1p` reduces skew sharply from **`6.39` to `0.76`**. Because Logistic Regression does not assume normally distributed inputs—only well-behaved log-odds without extreme outlier leverage—pairing `log1p(Rainfall)` with binary rain indicators (`HasAnyRain = Rainfall > 0` alongside `RainToday`) forms a clean two-part ("hurdle") representation.

![Raw vs. log1p distributions of Rainfall and Evaporation](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig2_4_skew_distributions.png)

### 2.5 Predictive Signal & Feature–Target Relationships

Evaluating labeled rows (`n = 142,193`) uncovers the central modeling tension of this dataset: **three of the four strongest linear predictors of `RainTomorrow` are also the features most heavily affected by station-level missingness**:

- **Top linear correlations with `RainTomorrow`:** `Sunshine` (**`r = -0.451`**, `48.01%` missing), `Humidity3pm` (**`r = +0.446`**, `3.10%` missing), `Cloud3pm` (**`r = +0.382`**, `40.81%` missing), and `Cloud9am` (**`r = +0.317`**, `38.42%` missing), followed by intra-day humidity rise `HumidityDiff = Humidity3pm - Humidity9am` (`r = +0.268`), `Pressure9am` (`r = -0.246`), `Rainfall` (`r = +0.239`), and `WindGustSpeed` (`r = +0.234`).
- **Clear median shifts between dry and rainy next-days:** On days followed by rain (`RainTomorrow = Yes`), median `Humidity3pm` jumps from **`47%` to `70%`**, median `Sunshine` drops by more than half from **`9.4 h` to `4.3 h`**, median `Cloud3pm` climbs from **`4` to `7` oktas**, and median `Pressure3pm` falls from **`1016.0` to `1012.2 hPa`**.
- **Persistence signal:** Simply knowing `RainToday` shifts tomorrow's rain probability more than threefold—`P(RainTomorrow = Yes | RainToday = No) = 15.19%` versus `P(RainTomorrow = Yes | RainToday = Yes) = 46.41%`.
- **Opposite `Location × Month` seasonality:** Australia's climates follow inverted seasonal cycles. `Darwin` peaks in the January monsoon (`64.5%` rain rate in Jan vs. `0.0%` in Jul), `Perth` peaks in the July Mediterranean winter (`43.0%` in Jul vs. `6.8%` in Jan), and `Sydney` rains relatively steadily year-round (`23.3%`–`34.8%`). Linear models without `Location × Month` interactions cannot represent these opposing seasonal curves.

![Key predictive signals and opposite regional seasonality](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig2_5_predictive_signals.png)

### Section 2 Takeaways for Modeling

1. **Preserve all stations:** Never use complete-case `dropna()`. Pair native `NaN`-aware tree models with missingness indicators, and impute strictly within the training fold for linear models.
2. **Respect calendar continuity and chronology:** Guard lag and rolling features with explicit calendar-date checks (`Date.diff(k) == k` and `rolling('3D', on='Date')`), and split strictly by year (`<= 2015` / `2016` / `2017`).
3. **Model interactions and evaluate regionally:** `Location × Month` and `Location × WindDir` dynamics explain why simple additive models underfit regional climates—and why we benchmark raw baselines first before engineering interaction features.

---

## 3. Experimental Design, Validation & Core Data Cleaning

With our data audit complete, we lock down the experimental protocol before fitting any model. Every rule below is implemented centrally in [data_prep.py](src/data_prep.py) and [metrics.py](src/metrics.py), and verified by [02_verify_split.py](scripts/02_verify_split.py).

### 3.1 Target Filtering & Model-Agnostic Core Cleaning

We intentionally separate **model-agnostic data hygiene** (true regardless of algorithm) from **model-specific preprocessing** (deferred to Sections 4–5):

- **Target filtering & schema guardrail:** We assert that `RISK_MM` is absent on load and drop the **`3,267` rows (`2.25%`)** where `RainTomorrow` is missing—leaving **`142,193` labeled observations** (`target = 1` for `"Yes"`, `0` for `"No"`). Target labels are never imputed.
- **Unambiguous anomaly cleaning:**
  - Map WMO cloud code **`9`** (*"sky obscured"*) to `NaN` in `Cloud9am` (`2` labeled rows) and `Cloud3pm` (`1` labeled row) while preserving explicit binary flags (`Cloud9am_is_obscured`, `Cloud3pm_is_obscured`).
  - Map physically implausible **`0%`** relative humidity readings to `NaN` in `Humidity9am` (`1` labeled row) and `Humidity3pm` (`4` labeled rows).
- **Predictor `NaN`s left intact:** No imputation, scaling, or encoding happens in `load_and_clean_core()`. Tree models receive those native `NaN`s directly, whereas Logistic Regression fits its own imputer and scaler strictly inside a Train-only `Pipeline`.

### 3.2 Chronological Split & Temporal Guardrails

Because synoptic weather systems persist across consecutive days, random train/test splitting leaks tomorrow's conditions across neighboring rows. Instead, we partition the `142,193` labeled records strictly by calendar date via `chronological_split()`, asserting zero date overlap and full coverage of all `49` stations in every split:

**Table 3.1: Chronological Split Summary (`n = 142,193` Labeled Rows)**

| Split | Date Window | Rows (Share) | Stations | `RainTomorrow = Yes` | Calendar Gaps (`> 1` day) |
| :--- | :--- | ---: | :---: | ---: | :---: |
| **Train** | `2007-11-01` – `2015-12-31` | `116,219` (`81.73%`) | `49 / 49` | `22.31%` | `143` (within train) |
| **Validation** | `2016-01-01` – `2016-12-31` | `17,508` (`12.31%`) | `49 / 49` | `23.89%` | `0` |
| **Held-Out Test** | `2017-01-01` – `2017-06-25` | `8,466` (`5.95%`) | `49 / 49` | `20.82%` | `0` |

Two seasonal details stand out in this split:
- **Full-year validation (`2016`):** Spans all 12 months with zero calendar gaps, making it ideal for hyperparameter tuning, probability calibration, and decision-threshold selection.
- **Six-month test window (`2017`):** Because the archive ends on `2017-06-25`, the held-out test set covers **January–June** only. Comparing the same `Jan–Jun` window in Train (`22.17%`) and Validation (`22.33%`) confirms that `2017`'s `20.82%` rain rate reflects natural year-to-year climate variability combined with partial-year coverage rather than a data artifact.

![Chronological train, validation, and test split timeline](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig3_1_chronological_split.png)

### 3.3 Evaluation Metric Suite & Regional Disaggregation

With a `22.42%` positive rate, a trivial model predicting `"No"` every day scores `77.58%` accuracy. To measure real forecasting skill across ranking, calibration, and binary decisions, we track a multi-metric suite in [metrics.py](src/metrics.py):

**Table 3.2: Evaluation Metric Suite**

| Metric | Category | Why We Track It |
| :--- | :--- | :--- |
| **PR-AUC** | Ranking (threshold-free) | Primary metric for imbalanced rain events; penalizes false alarms when rain is rare |
| **ROC-AUC** | Ranking (threshold-free) | Measures overall class separation across all probability thresholds |
| **Log-Loss & Brier Score** | Probability calibration | Rain forecasts are probabilities—penalizes overconfident wrong predictions |
| **F1 & MCC** | Thresholded decision | Evaluates hard `Yes`/`No` calls at the validation-tuned threshold (`MCC` handles imbalance cleanly) |

To prevent global averages from masking failures in dry or monsoon climates, we also map all `49` stations in [data_prep.py](src/data_prep.py) into four Australian macro-climate zones for disaggregated evaluation:
- **Temperate Coastal** (`20` stations, `59,359` rows): **`26.95%`** rain rate
- **Tropical / Subtropical** (`6` stations, `16,913` rows): **`24.06%`** rain rate
- **Temperate Inland** (`16` stations, `46,575` rows): **`20.76%`** rain rate
- **Arid / Semi-Arid** (`7` stations, `19,346` rows): **`11.07%`** rain rate

### 3.4 Leakage Prevention Contract

Every modeling script in Sections 4–7 enforces four non-negotiable guardrails:
1. **Strict chronological boundaries:** `Train.max(Date) < Val.min(Date)` and `Val.max(Date) < Test.min(Date)` asserted programmatically.
2. **Zero target leakage:** `RISK_MM` and any unshifted future variables are asserted absent on load.
3. **Split-isolated fitting:** All imputers, scalers, encoders, probability calibrators, and classification thresholds are fit strictly on `Train` (`<= 2015`) or tuned on `Validation` (`2016`)—`2017` Test is touched only once for final evaluation.
4. **Calendar-verified lags:** Any temporal lag or rolling statistic checks `Date.diff(k) == k` or time-indexed windows so gaps never leak stale observations.

---

## 4. Baselines on Raw Cleaned Features

Before engineering a single domain feature, we establish honest "out-of-the-box" benchmarks in [03_baselines.py](scripts/03_baselines.py) using only the **23 raw cleaned columns** from Section 3 (`18` numeric + `5` categorical; `Date` dropped). Every downstream feature in Section 5 will have to earn its place by beating these numbers on the `2016` validation split (`n = 17,508`, `23.89%` rain rate).

### 4.1 Baseline Setup (No Domain Feature Engineering)

We evaluate four progressively stronger reference points, all fit strictly on `Train (<= 2015)` (`n = 116,219`):

1. **Dummy Always `"No"` (Majority-Class Floor):** Ignores all weather measurements and blindly guesses `"No"` every day (`0%` rain recall, exposing why `76.11%` accuracy is misleading), outputting the constant training rain prevalence (`22.31%`) for probability metrics.
2. **Baseline 0 — Meteorological Persistence (`RainTomorrow = RainToday`):** Applies the classic weather rule of thumb (*"tomorrow will be the same as today"*), using empirical training probabilities (`46.4%` rain tomorrow when it rained today vs. `15.2%` when dry) so ML gains are measured above natural day-to-day weather inertia.
3. **Baseline 1 — Logistic Regression (Minimal `Pipeline`):** Because linear models cannot accept `NaN`s or string categories, we wrap the bare minimum preprocessing inside a Train-only `scikit-learn` `Pipeline`—simple median imputation + `StandardScaler` on numerics, `"Missing"` fill + `OneHotEncoder` on categoricals, and default L2 `LogisticRegression(C=1.0)` (no `log1p`, no missingness flags, and no interaction terms yet):

```python
# Minimal Train-only preprocessing pipeline so raw cleaned features can feed Logistic Regression
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                      ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
])
logreg_pipe = Pipeline([("prep", preprocessor), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
```

4. **Baseline 2 — Default `HistGradientBoostingClassifier`:** Trains `scikit-learn`'s histogram gradient-boosted tree on the exact same `23` raw columns with **zero imputation or scaling**, letting the tree learn native missing-value splits and native categorical splits directly from `Train`.

### 4.2 Validation Results (`2016`)

**Table 4.1: Section 4 Raw-Feature Baselines on `2016` Validation (`n = 17,508`, `23.89%` Rain Rate)**

| Model | Threshold | PR-AUC | ROC-AUC | Log-Loss | Brier | F1 | MCC | Accuracy |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dummy Always `"No"`** | `0.50` | `0.2389` | `0.5000` | `0.5505` | `0.1821` | `0.0000` | `0.0000` | `0.7611` |
| **Persistence (`RainToday`)** | `0.40` | `0.3322` | `0.6379` | `0.5172` | `0.1688` | `0.4491` | `0.2733` | `0.7334` |
| **Logistic Regression (raw)** | `0.50` | `0.6982` | `0.8581` | `0.3770` | `0.1178` | `0.5978` | `0.5130` | `0.8372` |
| **Logistic Regression (raw, tuned)** | `0.30` | `0.6982` | `0.8581` | `0.3770` | `0.1178` | `0.6437` | `0.5242` | `0.8183` |
| **HistGradientBoosting (raw)** | `0.50` | `0.7509` | `0.8844` | `0.3436` | `0.1070` | `0.6479` | `0.5647` | `0.8519` |
| **HistGradientBoosting (raw, tuned)** | `0.36` | `0.7509` | `0.8844` | `0.3436` | `0.1070` | `0.6717` | `0.5673` | `0.8415` |

Three clear conclusions emerge immediately from this benchmark:

- **Accuracy is deceptive at the bottom:** Persistence actually scores *lower* accuracy (`73.34%`) than predicting `"No"` every day (`76.11%`), even though Persistence actually detects `45.49%` of rainy days (`F1 = 0.4491`, `MCC = 0.2733`) versus `0%` recall for Dummy.
- **Logistic Regression is a strong, well-calibrated linear baseline:** Even without any feature engineering, Logistic Regression more than doubles Persistence's `PR-AUC` (`0.3322 → 0.6982`), lifts `ROC-AUC` from `0.6379 → 0.8581`, and tracks the diagonal almost perfectly on the calibration curve (`Brier = 0.1178`). Lowering its decision threshold from `0.50 → 0.30` on `2016` validation boosts `F1` by `+0.0459` (`0.5978 → 0.6437`) without altering probabilities.
- **Default `HistGradientBoosting` beats raw Logistic Regression across every metric:** On the exact same raw columns, the tree booster adds **`+0.0527` PR-AUC** (`0.6982 → 0.7509`), **`+0.0263` ROC-AUC** (`0.8581 → 0.8844`), and cuts Log-Loss from `0.3770 → 0.3436` (`F1@0.36 = 0.6717`). That gap directly reflects native `NaN` splitting and automatic non-linear interactions.

![Precision-Recall, ROC, and Calibration curves for Section 4 baselines](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig4_1_baseline_curves.png)

*How to read this figure: In Panels A (`PR`) and B (`ROC`), curves closer to the **top-right / top-left** indicate stronger ranking; in Panel C (`Calibration`), curves closer to the dashed diagonal mean more reliable rain probabilities. Default `HistGradientBoosting` (green) leads raw `Logistic Regression` (blue) on ranking while both remain well calibrated.*

### 4.3 Physical Sanity Check: Logistic Regression Coefficients

Inspecting the largest standardized log-odds weights from our baseline Logistic Regression confirms that the linear model learned genuine atmospheric physics—while also exposing exactly why Section 5's engineered features are needed:

- **Dominant synoptic drivers:** **`Humidity3pm` (`+1.238`)** is the strongest positive weight (moist afternoon air strongly raises tomorrow's rain odds), while **`Pressure3pm` (`-1.223`)** is the strongest negative weight (low afternoon surface pressure signals approaching troughs/fronts). **`WindGustSpeed` (`+0.716`)** captures storm energy.
- **Collinearity hints at missing delta features:** Notice that `Pressure9am` takes a **positive** weight (`+0.866`) alongside `Pressure3pm`'s negative weight (`-1.223`). Together, $-1.223 P_{3\text{pm}} + 0.866 P_{9\text{am}}$ is mathematically equivalent to $-0.866(P_{3\text{pm}} - P_{9\text{am}}) - 0.357 P_{3\text{pm}}$—meaning Logistic Regression is already trying to reconstruct **intra-day pressure change**, which we will provide explicitly in Section 5.
- **Missingness carries real signal:** `RainToday_Missing` carries a large positive weight (`+0.636`), confirming that missingness itself is informative rather than random—justifying explicit `<col>_is_missing` flags in Section 5. *(And between valid categories, `RainToday_No` at `-0.995` is `0.504` log-odds lower than `RainToday_Yes` at `-0.491`, preserving persistence.)*

![Top standardized coefficients from Baseline Logistic Regression](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig4_2_logreg_coefficients.png)

### 4.4 Early Regional Slice (`2016` Validation by Climate Zone)

Disaggregating the tuned Section 4 baselines across Australia's four climate zones highlights where the linear baseline struggles most:

**Table 4.2: Section 4 Regional Breakdown on `2016` Validation (Tuned Thresholds)**

| Climate Zone | Rows | Rain Rate | LogReg PR-AUC | HGB PR-AUC | Δ PR-AUC | LogReg F1 | HGB F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Temperate Coastal** | `7,098` | `28.40%` | `0.7188` | `0.7822` | `+0.0634` | `0.6581` | `0.7018` |
| **Temperate Inland** | `5,789` | `23.56%` | `0.7030` | `0.7455` | `+0.0425` | `0.6438` | `0.6620` |
| **Tropical / Subtropical** | `2,109` | `21.81%` | `0.6378` | `0.6831` | `+0.0453` | `0.6172` | `0.6232` |
| **Arid / Semi-Arid** | `2,512` | `13.65%` | `0.6281` | `0.6660` | `+0.0379` | `0.5918` | `0.5895` |

The largest raw gap appears in **Temperate Coastal** (`+0.0634` PR-AUC for `HistGradientBoosting`), where coastal wind directions (`Location × WindDir`) and multi-day frontal passages interact non-linearly, followed by **Tropical / Subtropical** (`+0.0453`), where `Darwin`/`Cairns` monsoon seasonality flips relative to southern stations. Section 5 tests whether targeted feature engineering closes part of this gap for Logistic Regression and pushes the tree model even higher.

---

## 5. Feature Engineering & Model-Specific Preprocessing

With our raw-feature benchmarks fixed (`PR-AUC = 0.6982` for Logistic Regression; `0.7509` for `HistGradientBoosting`), we now test whether domain-grounded feature engineering improves `2016` validation performance in [features.py](src/features.py) and [04_feature_engineering.py](scripts/04_feature_engineering.py). All model hyperparameters remain frozen at their Section 4 defaults so every change isolates feature value alone.

### 5.1 Model-Agnostic Features vs. Model-Specific Representations

We build causal day-$t$ features in five cumulative stages (`Stage 0 → Stage 4`), explicitly separating shared physical signals from what linear and tree models need separately:

- **Stage 1 — Model-Specific Preprocessing:**
  - *Logistic Regression:* Replaces raw `Rainfall` and `Evaporation` with `log1p` transforms plus `HasAnyRain = (Rainfall > 0)` (a two-part hurdle representation for zero-inflated rainfall), replaces global median imputation with Train-only station-level medians + explicit `<col>_is_missing` flags (`>= 1%` missingness), and replaces 48 wind one-hot dummies with continuous `(sin, cos)` and `(u, v)` wind vectors (`121 → 106` features).
  - *`HistGradientBoosting`:* Keeps native `NaN`s and raw scales intact, adding `n_missing_raw` and continuous wind vector components (`23 → 36` features).
- **Stage 2 — Intra-Day Synoptic Deltas, Seasonality & Linear Interactions:**
  - Shared features: intra-day changes (`PressureDiff = Pressure3pm - Pressure9am`, `HumidityDiff`, `TempDiff`, `TempRange = MaxTemp - MinTemp`, `WindSpeedDiff`, `CloudDiff`), afternoon `DewPointProxy3pm`, and cyclical day-of-year (`doy_sin`, `doy_cos`, `Month`).
  - *Logistic Regression only:* Upgrades imputation to `(Location, Month) → Location → Train` medians and adds explicit `Location × Season` (`doy_sin`, `doy_cos`) and `Location × Wind3pm (u, v)` interactions (`106 → 317` features).
- **Stage 3 — Gap-Safe Calendar Lags & 3-Day Rolling Trends:**
  - Uses **Method A** (`Date.diff(k).dt.days == k` with `.where()`) per station so missing months (`2011-04`, `2012-12`, `2013-02`) produce honest `NaN` lags instead of month-old values: 1-day lags (`Pressure3pm`, `Humidity3pm`, `Rainfall`, `Sunshine`, `MaxTemp`, `WindGustSpeed`), 2-day lags (`Pressure3pm`, `Rainfall`), 1-day pressure/humidity changes, plus calendar-aware `.rolling("3D", on="Date")` summaries (`Rainfall_roll3d_sum`, `Humidity3pm_roll3d_mean`, `Pressure3pm_roll3d_mean`). Logistic Regression again applies `log1p` to rainfall lags.
- **Stage 4 — Spatial Metadata & Same-Day Neighbor Signals:**
  - Attaches station `Latitude` and `Longitude` plus six inverse-distance-weighted (IDW) same-day averages across each station's `k = 3` nearest neighbor stations (`nbr_Humidity3pm`, `nbr_Pressure3pm`, `nbr_PressureDiff`, `nbr_Rainfall`, `nbr_Sunshine`, `nbr_RainToday_rate`). Crucially, when a station lacks a sunshine sensor (`19/49` stations), `nbr_Sunshine` borrows same-day sunshine from nearby stations that have one.

### 5.2 Controlled Ablation Results on `2016` Validation

**Table 5.1: Controlled Feature Ablation on `2016` Validation (`n = 17,508`)**

| Stage | Model | Features | PR-AUC | ROC-AUC | Log-Loss | Brier | Tuned F1 (`Thresh`) | MCC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 0: Raw Cleaned (Sec 4)** | Logistic Regression | `121` | `0.6982` | `0.8581` | `0.3770` | `0.1178` | `0.6437` (`0.300`) | `0.5242` |
| **Stage 1: + Model-Specific Prep** | Logistic Regression | `106` | `0.7050` | `0.8607` | `0.3736` | `0.1165` | `0.6446` (`0.340`) | `0.5284` |
| **Stage 2: + Deltas & Season** | Logistic Regression | `317` | `0.7351` | `0.8784` | `0.3530` | `0.1099` | `0.6685` (`0.310`) | `0.5565` |
| **Stage 3: + Gap-Safe Lags** | Logistic Regression | `343` | `0.7399` | `0.8813` | `0.3494` | `0.1086` | `0.6711` (`0.270`) | `0.5585` |
| **Stage 4: + Spatial Neighbors** | Logistic Regression | `357` | **`0.7461`** | **`0.8869`** | **`0.3433`** | **`0.1069`** | **`0.6771`** (`0.295`) | **`0.5677`** |
| **Stage 0: Raw Cleaned (Sec 4)** | HistGradientBoosting | `23` | `0.7509` | `0.8844` | `0.3436` | `0.1070` | `0.6717` (`0.360`) | `0.5673` |
| **Stage 1: + Model-Specific Prep** | HistGradientBoosting | `36` | `0.7486` | `0.8838` | `0.3446` | `0.1072` | `0.6737` (`0.320`) | `0.5652` |
| **Stage 2: + Deltas & Season** | HistGradientBoosting | `46` | `0.7558` | `0.8868` | `0.3407` | `0.1061` | `0.6760` (`0.340`) | `0.5699` |
| **Stage 3: + Gap-Safe Lags** | HistGradientBoosting | `59` | `0.7579` | `0.8866` | `0.3401` | `0.1055` | `0.6811` (`0.325`) | `0.5757` |
| **Stage 4: + Spatial Neighbors** | HistGradientBoosting | `67` | **`0.7700`** | **`0.8948`** | **`0.3304`** | **`0.1026`** | **`0.6899`** (`0.335`) | **`0.5892`** |

![Controlled feature engineering ablation across Stages 0 to 4](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig5_1_feature_ablation.png)

*Reading guide: In Panel A (`PR-AUC`), **higher is better**; in Panel B (`Log-Loss`), **lower is better**. Green (`HistGradientBoosting`) leads blue (`Logistic Regression`) in both panels while both models steadily improve from `S0` to `S4`.*

### 5.3 What Actually Moved the Needle (and What Didn't)

1. **Feature engineering transformed Logistic Regression (`+0.0479` PR-AUC):** Moving from Stage 0 to Stage 4 lifted Logistic Regression's `PR-AUC` from `0.6982 → 0.7461` (`+0.0479`), cut `Log-Loss` from `0.3770 → 0.3433`, and lifted `ROC-AUC` (`0.8869`) slightly past the **un-engineered Stage 0 `HistGradientBoosting` tree (`0.8844`)**. In **Arid / Semi-Arid** regions at Stage 4, engineered Logistic Regression (`PR-AUC = 0.6982`, `ROC-AUC = 0.9145`) even edges out default `HistGradientBoosting` (`PR-AUC = 0.6957`, `ROC-AUC = 0.9131`).
2. **Stage 2 (`+0.0301` PR-AUC) was Logistic Regression's single biggest breakthrough:** Giving the linear model explicit `Location × Season`, `Location × Wind3pm`, and intra-day deltas fixed the exact regional interaction blindness diagnosed in Sections 2 and 4.
3. **Stage 1 wind vectors alone slightly hurt `HistGradientBoosting` (`0.7509 → 0.7486`):** Because tree splits already handle raw 16-point compass categories natively, adding 12 redundant `(sin, cos, u, v)` wind columns diluted default tree splits—confirming why tree models shouldn't blindly inherit linear feature encodings.
4. **Stage 4 spatial neighbors gave `HistGradientBoosting` its largest jump (`+0.0121` PR-AUC):** Adding `Latitude`/`Longitude` and same-day IDW neighbor conditions lifted `HistGradientBoosting` from `0.7579 → 0.7700` PR-AUC (`0.8948` ROC-AUC, `0.3304` Log-Loss, `0.6899` F1)—reflecting the regional synoptic weather patterns (`nbr_Pressure3pm`, `nbr_Humidity3pm`, `nbr_Sunshine`) that single-station rows miss.

Both model families achieve their best `2016` validation ranking and calibration at **Stage 4**, so we carry Stage 4 forward into Section 6 for hyperparameter tuning and probability calibration (testing whether dropping Stage 1's redundant wind vectors for trees helps even further during tuning).

---

## 6. Model Selection, Hyperparameter Tuning & Calibration

With Stage 4 features established, we compare and tune five model families in [05_model_tuning_calibration.py](scripts/05_model_tuning_calibration.py) strictly on `Train (<= 2015)` → `Validation (2016)`, keeping the `2017` test split untouched.

### 6.1 Tree Feature-Set Check & Hyperparameter Tuning Across Five Families

Before tuning tree boosters, we verified whether Section 5's Stage 1 continuous wind vector columns (`12` features) helped or hurt when combined with Stage 2–4 features. On `2016` validation, default `HistGradientBoosting` scored **`PR-AUC = 0.7700`** (`ROC-AUC = 0.8948`, `Log-Loss = 0.3304`) with all **`67` Stage 4 features** versus `PR-AUC = 0.7668` (`ROC-AUC = 0.8941`, `Log-Loss = 0.3317`) with the `55`-feature pruned set—so all four gradient-boosted tree families use the full **`67`-feature** Stage 4 matrix (while Logistic Regression uses its **`357`-feature** Stage 4 linear pipeline).

We then ran targeted hyperparameter sweeps across all five families (`C` regularization sweep for Logistic Regression; learning rate, tree depth/leaves, minimum leaf size, subsampling, and L2 regularization with early stopping for the four GBDT libraries):

**Table 6.1: Best Tuned Model per Family on `2016` Validation (`n = 17,508`)**

| Model | Winning Hyperparameters (`2016` Val) | PR-AUC | ROC-AUC | Log-Loss | Brier | ECE (10 bins) | Tuned F1 (`Thresh`) | MCC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CatBoost** | `iters=1314, depth=8, l2_leaf_reg=12.0, lr=0.04` | **`0.7823`** | **`0.9023`** | **`0.3195`** | **`0.0993`** | **`0.0091`** | **`0.6995`** (`0.355`) | **`0.6021`** |
| **LightGBM** | `n_est=722, num_leaves=63, min_child=60, colsample=0.75, l2=5.0, lr=0.03` | `0.7808` | `0.9012` | `0.3219` | `0.1001` | `0.0150` | `0.6949` (`0.340`) | `0.5964` |
| **XGBoost** | `n_est=1113, max_depth=6, min_child_wt=30, colsample=0.75, l2=5.0, lr=0.03` | `0.7800` | `0.9006` | `0.3222` | `0.1004` | `0.0122` | `0.6956` (`0.365`) | `0.5996` |
| **HistGradientBoosting** | `max_leaf_nodes=63, min_samples_leaf=50, l2=2.0, lr=0.03` | `0.7774` | `0.8992` | `0.3247` | `0.1010` | `0.0116` | `0.6913` (`0.300`) | `0.5882` |
| **Logistic Regression (Stage 4)** | `C=1.0` (`L2`) | `0.7461` | `0.8869` | `0.3433` | `0.1069` | `0.0099` | `0.6771` (`0.295`) | `0.5677` |

Three takeaways stand out from Table 6.1:
- **Tuning boosted `HistGradientBoosting` by `+0.0074` PR-AUC (`0.7700 → 0.7774`)** simply by lowering the learning rate (`0.10 → 0.03`), increasing `max_leaf_nodes` (`31 → 63`), and adding L2 leaf regularization (`2.0`).
- **All three external GBDT libraries break the `0.90` ROC-AUC and `0.78` PR-AUC barriers**, clustering tightly within `0.0023` PR-AUC of one another—confirming that the gains come from clean Stage 4 spatio-temporal features rather than library luck.
- **CatBoost leads every single metric** (`PR-AUC = 0.7823`, `ROC-AUC = 0.9023`, `Log-Loss = 0.3195`, `Brier = 0.0993`, `F1 = 0.6995`, `MCC = 0.6021`), likely aided by its ordered target encoding of `Location` and the three 16-level wind direction categoricals.

### 6.2 Probability Calibration & Class-Weighting Trade-Off

Because rain forecasts are consumed as probabilities—and because we address the `22.4%` class imbalance directly at decision time—we ran two checks on `2016` validation: (1) **5-fold out-of-fold (OOF) post-hoc calibration** (Platt scaling and Isotonic regression) on CatBoost, and (2) **inverse-frequency class weighting** (`scale_pos_weight = 3.48` for CatBoost; `class_weight = "balanced"` for Logistic Regression):

**Table 6.2: Probability Calibration & Class-Weighting Comparison (`2016` Validation)**

| Variant | PR-AUC | ROC-AUC | Log-Loss | Brier | ECE (10 bins) | Tuned F1 (`Thresh`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CatBoost (Unweighted Raw)** | **`0.7823`** | **`0.9023`** | **`0.3195`** | **`0.0993`** | `0.0091` | **`0.6995`** (`0.355`) |
| **CatBoost + 5-fold OOF Platt** | `0.7820` | `0.9022` | `0.3195` | `0.0993` | `0.0066` | `0.6993` (`0.350`) |
| **CatBoost + 5-fold OOF Isotonic** | `0.7761` | `0.9007` | `0.3213` | `0.0995` | **`0.0038`** | `0.6982` (`0.315`) |
| **CatBoost (`scale_pos_weight=3.48`)** | `0.7792` | `0.9020` | `0.3847` | `0.1230` | `0.1220` | `0.6976` (`0.640`) |
| **LogReg Stage 4 (`class_weight="balanced"`)** | `0.7435` | `0.8873` | `0.4293` | `0.1369` | `0.1440` | `0.6765` (`0.635`) |

- **Unweighted CatBoost is already tightly calibrated (`ECE = 0.0091`, `Brier = 0.0993`):** OOF Platt scaling leaves `Log-Loss` (`0.3195`) and `Brier` (`0.0993`) unchanged while trimming `PR-AUC` slightly (`0.7823 → 0.7820`), and OOF Isotonic hurts both `PR-AUC` (`0.7761`) and `Log-Loss` (`0.3213`) by introducing step-function ties. We therefore **keep raw unweighted CatBoost probabilities** without extra post-hoc calibration complexity.
- **Class weighting hurts calibration without helping recall/F1:** As Panel B shows, `scale_pos_weight = 3.48` bows the red reliability curve sharply below the diagonal—inflating `Log-Loss` (`0.3195 → 0.3847`), worsening `ECE` over 13× (`0.0091 → 0.1220`), and shifting the optimal F1 threshold up to `0.640`—all while scoring slightly *lower* `PR-AUC` (`0.7792`) and `F1` (`0.6976`) than unweighted CatBoost at threshold `0.355`. Training on true class priors and tuning the decision threshold on `2016` validation is strictly better.

![Tuned model comparison and probability calibration on 2016 validation](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig6_1_model_selection_calibration.png)

*How to read & interpret this figure:*
- **Panel A (Model Ranking):** Longer horizontal bars indicate higher `PR-AUC` (better precision–recall trade-off across all thresholds). Every tuned gradient-boosted tree family surpasses `0.777` `PR-AUC` and outperforms Stage 4 Logistic Regression (`0.7461`), with **CatBoost** leading on `PR-AUC` (`0.7823`), `ROC-AUC` (`0.9023`), and `Log-Loss` (`0.3195`).
- **Panel B (What the `Perfectly Calibrated` Line Means):** The dashed 45° diagonal (where predicted probability equals the observed share of rainy days) represents an ideal probabilistic forecaster whose predicted rain probabilities match real-world outcomes—for example, across all days given a `40%` forecast, it actually rains `40%` of the time. Unweighted CatBoost (green) and Stage 4 Logistic Regression (blue) track this diagonal closely (`ECE < 0.01`), so their probabilities are trustworthy out of the box. Curves **below** the diagonal **over-predict** rain: class-weighted CatBoost (red) bows sharply underneath—predicting around `62%` rain probability on days that actually rain only `~37%` of the time—destroying probability reliability (`ECE = 0.1220`) without improving ranking or F1.

### 6.3 Final Candidates Locked for Held-Out `2017` Evaluation

We freeze all hyperparameters, calibration choices, and decision thresholds in [section6_best_configs.json](results/section6_best_configs.json) before touching the `2017` test set once in Section 7:

1. **Persistence (`RainToday`)** — non-ML meteorological lower bound (`threshold = 0.40`).
2. **Logistic Regression (Section 4 Raw Baseline)** — `C = 1.0`, raw `23`-feature minimal pipeline (`threshold = 0.300`).
3. **Logistic Regression (Stage 4 Engineered)** — `C = 1.0`, `357`-feature pipeline with hurdle `log1p`, `(Location, Month)` medians, missingness flags, and `Location × Season/Wind` interactions (`threshold = 0.295`).
4. **LightGBM (Stage 4 Tuned)** — strong fast GBDT runner-up (`n_estimators = 722`, `num_leaves = 63`, `lr = 0.03`, `threshold = 0.340`).
5. **CatBoost (Stage 4 Tuned, Primary Champion)** — `iterations = 1314`, `depth = 8`, `l2_leaf_reg = 12.0`, `learning_rate = 0.04`, unweighted calibrated probabilities (`threshold = 0.355`).

---

## 7. Final Evaluation, Regional Breakdown & Error Analysis

With all hyperparameters, calibration choices, and decision thresholds frozen in [section6_best_configs.json](results/section6_best_configs.json), [06_final_test_evaluation.py](scripts/06_final_test_evaluation.py) refits each candidate **once** on the full development history (`Train + Validation <= 2016`, `n = 133,727`) and evaluates **once** on the untouched held-out `2017` test split (`2017-01-01` to `2017-06-25`, `n = 8,466`, `20.82%` rain rate, `0` calendar gaps, all `49/49` stations active).

### 7.1 Final Held-Out Test Leaderboard (`2017`, `n = 8,466`)

**Table 7.1: Final Held-Out `2017` Test Leaderboard (`n = 8,466`, `20.82%` Rain Rate)**

| Model | Locked Thresh | PR-AUC | ROC-AUC | Log-Loss | Brier | ECE (10 bins) | F1 | MCC | Precision | Recall | Accuracy |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dummy Always `"No"`** | `0.500` | `0.2082` | `0.5000` | `0.5125` | `0.1652` | `0.0169` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.7918` |
| **Persistence (`RainToday`)** | `0.400` | `0.3324` | `0.6688` | `0.4637` | `0.1468` | `0.0126` | `0.4743` | `0.3325` | `0.4646` | `0.4844` | `0.7764` |
| **LogReg (Raw)** | `0.300` | `0.6725` | `0.8643` | `0.3479` | `0.1081` | `0.0126` | `0.6143` | `0.5088` | `0.5937` | `0.6364` | `0.8336` |
| **LogReg (Stage 4)** | `0.295` | `0.7252` | `0.8908` | `0.3172` | `0.0972` | **`0.0064`** | `0.6596` | `0.5636` | `0.6086` | **`0.7198`** | `0.8453` |
| **LightGBM (Stage 4)** | `0.340` | `0.7664` | `0.9080` | `0.2928` | `0.0901` | `0.0090` | **`0.6890`** | **`0.6042`** | `0.6665` | `0.7130` | `0.8659` |
| **CatBoost (Stage 4)** | `0.355` | **`0.7686`** | **`0.9086`** | **`0.2917`** | **`0.0892`** | `0.0070` | `0.6885` | `0.6041` | **`0.6697`** | `0.7085` | **`0.8665`** |

Three held-out findings confirm that every design step from Sections 3–6 generalizes forward in time:

1. **Consistent cumulative gains from baselines to spatio-temporal GBDTs:** On unseen `2017` dates, **CatBoost (Stage 4)** delivers **`+0.4362` PR-AUC** over Meteorological Persistence (`0.3324 → 0.7686`), **`+0.0961` PR-AUC** over raw-feature Logistic Regression (`0.6725 → 0.7686`), and **`+0.0434` PR-AUC** over our heavily engineered Stage 4 Logistic Regression (`0.7252 → 0.7686`).
2. **Independent GBDT families converge tightly:** **LightGBM (Stage 4)** finishes in a virtual dead heat (`PR-AUC = 0.7664`, `ROC-AUC = 0.9080`, `F1 = 0.6890`, `MCC = 0.6042`), confirming that the Stage 4 spatio-temporal features—not library-specific quirks—drive performance.
3. **Why `PR-AUC` shifts slightly between `2016` and `2017` while all other metrics improve:** Compared to `2016` validation (`PR-AUC = 0.7823`, `ROC-AUC = 0.9023`, `Log-Loss = 0.3195`, `Brier = 0.0993`), `2017` CatBoost actually improves on `ROC-AUC` (`0.9086`), `Log-Loss` (`0.2917`), and `Brier` (`0.0892`). Because `2017` spans a 6-month January–June window with a lower baseline rain rate (`20.82%` vs. `23.89%` in full-year `2016`), `PR-AUC` scales down naturally with positive class prevalence.

### 7.2 Regional & Station-Level Generalization

Global averages can conceal localized blind spots across Australia's diverse climates, so Table 7.2 and Figure 7.1 disaggregate `2017` test metrics across all four climate zones ([section7_test2017_by_region.csv](results/section7_test2017_by_region.csv)) and all `49` weather stations ([section7_test2017_by_station.csv](results/section7_test2017_by_station.csv)).

**Table 7.2: `2017` Held-Out Test Performance by Climate Zone**

| Climate Zone | Rows (`Rain %`) | LogReg (Raw) PR-AUC | LogReg (Stage 4) PR-AUC | CatBoost (Stage 4) PR-AUC | CatBoost ROC-AUC | CatBoost Brier | CatBoost F1 | CatBoost MCC |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tropical / Subtropical** | `1,036` (`29.83%`) | `0.7415` | `0.7956` | **`0.8087`** | `0.8957` | `0.1156` | `0.7147` | `0.5839` |
| **Temperate Coastal** | `3,449` (`25.72%`) | `0.6679` | `0.7234` | **`0.7787`** | `0.8940` | `0.1067` | `0.6989` | `0.5927` |
| **Temperate Inland** | `2,762` (`16.62%`) | `0.6558` | `0.7073` | **`0.7526`** | `0.9148` | `0.0742` | `0.6743` | `0.6066` |
| **Arid / Semi-Arid** | `1,219` (`8.86%`) | `0.5733` | `0.6150` | **`0.6238`** | `0.9157` | `0.0511` | `0.5758` | `0.5412` |

![Regional and station-level generalization on 2017 test](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig7_1_test2017_regional.png)

*How to read & interpret this figure:*
- **Panel A (Regional Bars):** Taller bars represent higher `PR-AUC`. Both Stage 4 feature engineering (blue vs. gray) and non-linear CatBoost modeling (green vs. blue) deliver consistent improvements in **every** Australian climate zone—not just wet coastal stations.
- **Panel B (Station Parity Scatter):** Each dot is one of the `49` weather stations comparing Stage 4 Logistic Regression (horizontal axis) against CatBoost (vertical axis). Any station **above** the dashed diagonal line (`42 / 49` stations) is one where CatBoost outperformed the engineered linear model, with the largest gains appearing in coastal/inland temperate sites (`Sale` `+0.1452`, `Melbourne` `+0.1221`, `Williamtown` `+0.1216`, `CoffsHarbour` `+0.1129`, `Albury` `+0.1125`).
- **Two important edge cases visible in Panel B:** First, arid **`AliceSprings`** sits near `PR-AUC = 0.3821` strictly because rain occurred on only `4.09%` of Jan–Jun `2017` days (`ROC-AUC` is actually `0.9373` with `Brier = 0.0349`). Second, across the **`19` stations with `100%` missing local `Sunshine`**, CatBoost achieves a higher mean `PR-AUC` (`0.7838`, `ROC-AUC = 0.9109`, `F1 = 0.6857`) than across the `30` `Sunshine`-equipped stations (`0.7364`, `ROC-AUC = 0.8990`, `F1 = 0.6601`), proving that same-day spatial neighbor features cleanly bridge missing station sensors.

### 7.3 Model Interpretability: Exact TreeSHAP on `2017` Test

To verify that CatBoost learned genuine atmospheric physics rather than spurious correlations, we computed exact native TreeSHAP values across all `8,466` rows of the `2017` test set ([section7_shap_top20.csv](results/section7_shap_top20.csv)):

![CatBoost exact TreeSHAP interpretability on 2017 test](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig7_2_shap_interpretability.png)

*How to read & interpret this figure:*
- **Panel A (Global Driver Ranking):** Longer horizontal bars mean a feature exerts a stronger average pull (higher mean `|SHAP|` in log-odds) on CatBoost's next-day rain predictions, color-coded by whether the feature is a raw measurement, gap-safe lag, or spatial neighbor signal.
- **Panel B (Non-Linear Dependence Plot):** Moving left to right shows increasing afternoon humidity (`Humidity3pm`), while moving up shows how strongly that humidity increases predicted rain odds (points above `0.0` push toward predicting rain). Color encodes barometric pressure (`Pressure3pm`), where red indicates lower pressure (`~1005 hPa`) and blue indicates high pressure (`~1025+ hPa`).

Three structural insights emerge from Figure 7.2:

- **Spatial neighbor signals rank among the strongest predictors overall:** While raw **`Humidity3pm` (`0.4912`)** leads all features, engineered **`nbr_Sunshine` (`0.3799`)** ranks **#2 overall**—ahead of `WindGustSpeed` (`0.3476`, #3), `nbr_Humidity3pm` (`0.2919`, #4), `nbr_Pressure3pm` (`0.2404`, #5), and raw local `Sunshine` (`0.2209`, #6). Because `19` stations lack sunshine sensors, `nbr_Sunshine` provides near-complete daily coverage across the station network.
- **8 of the Top 15 drivers are engineered spatio-temporal features:** Six spatial features (`nbr_Sunshine`, `nbr_Humidity3pm`, `nbr_Pressure3pm`, `Longitude`, `nbr_PressureDiff`, `Latitude`) and two gap-safe 1-day deltas (`Pressure3pm_delta1d` #9 at `0.1608`; `Humidity3pm_delta1d` #11 at `0.1349`) earn Top 15 importance, directly validating Sections 2 and 5.
- **Why CatBoost beats Logistic Regression (Panel B):** A linear model applies a constant slope per percentage point of humidity. CatBoost learns a pronounced S-curve threshold: below `~55%` `Humidity3pm`, SHAP values remain negative (`-1.0` to `0.0`), then curve sharply upward above `~60%`—and surge highest when humid air coincides with falling low pressure (red dots in the top-right corner, signaling an active rain front).

### 7.4 Error & Failure-Mode Analysis and Out-of-Time Calibration

Finally, we audit *where* CatBoost (`threshold = 0.355`) still makes mistakes by grouping consecutive `2017` test days (`n = 8,323`) according to actual next-day rainfall in millimeters ([section7_error_buckets.csv](results/section7_error_buckets.csv)):

**Table 7.3: CatBoost Classification Error Rate by Actual Next-Day Rainfall (`n = 8,323` Consecutive `2017` Days, Locked Threshold `0.355`)**

| Actual Next-Day Rainfall (`Binary Label`) | Days (`n`) | Errors (`FP / FN`) | Error Rate | Mean Predicted Prob |
| :--- | ---: | :---: | ---: | ---: |
| **`0.0 mm` (Dry / `"No"`)** | `5,492` | `320` (`320 FP / 0 FN`) | **`5.8%`** | `0.094` |
| **`0.1–1.0 mm` (Trace / `"No"`)** | `1,095` | `287` (`287 FP / 0 FN`) | `26.2%` | `0.243` |
| **`1.1–2.5 mm` (Light / `"Yes"`)** | `427` | `192` (`0 FP / 192 FN`) | **`45.0%`** | `0.433` |
| **`2.6–10.0 mm` (Moderate / `"Yes"`)** | `737` | `227` (`0 FP / 227 FN`) | `30.8%` | `0.549` |
| **`> 10.0 mm` (Heavy / `"Yes"`)** | `572` | `89` (`0 FP / 89 FN`) | `15.6%` | `0.698` |

![CatBoost failure-mode analysis and out-of-time calibration on 2017 test](https://raw.githubusercontent.com/Minhhoang2606/rain-forecasting-australia/main/figures/fig7_3_error_analysis.png)

*How to read & interpret this figure:*
- **Panel A (Error Rate by Rainfall Magnitude):** Taller bars show where misclassifications occur. Errors spike dramatically right around the dataset's binary `1.0 mm` cutoff (`0.1–1.0 mm` trace drizzle vs. `1.1–2.5 mm` light rain), while genuinely dry days (`0.0 mm`) and heavy storms (`> 10.0 mm`) are separated much more cleanly.
- **Panel B (Out-of-Time Reliability Diagram):** Just like Figure 6.1B, lines close to the dashed **`Perfectly Calibrated`** diagonal show that predicted rain probabilities match actual observed `2017` rain rates across confidence levels. All three Stage 4 models stay tightly aligned to the diagonal out-of-time without needing post-hoc recalibration on `2017`.

Taken together, Table 7.3 and Figure 7.3 reveal the physical ceiling of binary next-day classification:

- **Borderline drizzle near `1.0 mm` dominates total errors:** The two narrow bins straddling the binary threshold (`0.1–2.5 mm`) represent only **`18.3%` of days** (`1,522 / 8,323`) yet generate **`43.0%` of all mistakes** (`479 / 1,115` total errors). Mean predicted probabilities rise smoothly and sensibly with rainfall intensity (`0.094 → 0.243 → 0.433 → 0.549 → 0.698`), meaning the model recognizes uncertainty on marginal drizzle days rather than failing randomly.
- **Zero-drift out-of-time calibration:** Unweighted **CatBoost** (`ECE = 0.0070`, `Brier = 0.0892`), **Stage 4 Logistic Regression** (`ECE = 0.0064`), and **LightGBM** (`ECE = 0.0090`) all preserve sub-`0.01` calibration error on unseen `2017` dates—making the raw probability output directly usable for risk-aware forecasting thresholds.

---

## 8. Limitations, Extensions & Key Takeaways

### 8.1 Dataset & Modeling Limitations

1. **Historical cutoff & partial `2017` test seasonality:** Observations end on `2017-06-25`, so the held-out `2017` test split (`n = 8,466`, `20.82%` rain rate) covers only the January–June half-year and omits the southern Australian winter–spring wet peak (`July–November`). Multi-year climate drivers such as El Niño, La Niña, and the Indian Ocean Dipole also shift regional rainfall baselines over time, meaning operational deployment requires rolling refreshes from current Australian Bureau of Meteorology (BOM) archives or ERA5 reanalysis.
2. **Surface-only station snapshot:** The `23` raw columns capture ground-level `9am`/`3pm` readings without upper-atmosphere pressure profiles, satellite infrared cloud imagery, or Doppler radar—creating an irreducible predictability ceiling for rapid afternoon thunderstorms and fast-moving coastal squalls.
3. **Binary threshold discretization (`> 1.0 mm`):** Discretizing continuous rainfall into `0` vs. `1` at `1.0 mm` penalizes borderline predictions equally. As Section 7.4 showed, **`43.0%` of all CatBoost mistakes (`479 / 1,115`) occur inside the narrow `0.1–2.5 mm` band (`18.3%` of days)** where physical conditions look nearly identical on `0.8 mm` trace drizzle versus `1.2 mm` light rain.
4. **Single global decision threshold across climates:** Locking one validation F1 threshold (`0.355`) across both wet tropical sites (`Darwin`, `39.43%` rain rate) and arid desert stations (`AliceSprings`, `4.09%`) applies one uniform precision/recall trade-off across very different base rates and risk profiles.
5. **Static `49`-station spatial network:** Stage 4 inverse-distance-weighted (IDW) neighbor features (`k = 3` nearest stations) assume neighboring gauges stay online. Production ingestion must recompute weights dynamically whenever an adjacent station drops offline.

### 8.2 Natural Extensions & Next Steps

- **Two-stage continuous rainfall hurdle model:** Reverse Method A's gap-safe alignment (`Date.diff(-1).dt.days == -1`) per station to reconstruct true continuous next-day rainfall `Rainfall_{t+1}` (`n = 8,323` consecutive `2017` days). Pairing our calibrated occurrence classifier $P(\text{rain} > 0)$ with a Tweedie or log-normal severity regressor $E[\text{Rainfall} \mid \text{rain} > 0]$ turns binary alerts into expected millimeter forecasts without the `1.0 mm` cliff.
- **Ordinal severity forecasting:** Predict actionable rainfall tiers directly—Dry (`0.0 mm`), Trace (`0.1–1.0 mm`), Light (`1.1–5.0 mm`), Moderate (`5.1–15.0 mm`), and Heavy (`> 15.0 mm`)—rather than grouping `1.1 mm` drizzle and `50 mm` downpours under one `"Yes"` label.
- **Wind-aligned upwind neighbor weighting & NWP fusion:** Replace isotropic `k = 3` IDW neighbor averaging with directional *upwind* weights aligned to `WindDir3pm` so upstream fronts carry higher weight, or blend BOM station predictors with Numerical Weather Prediction (NWP) ensemble outputs (Model Output Statistics).
- **Rolling-year evaluation & cost-sensitive thresholding:** Benchmark across expanding annual test folds (e.g., `2012` through `2017`) to stress-test multi-year climate shifts, and let downstream consumers plug domain-specific false-positive and false-negative costs ($t^* = C_{\text{FP}} / (C_{\text{FP}} + C_{\text{FN}})$) directly into our calibrated CatBoost probabilities (`ECE = 0.0070`) without retraining.

### 8.3 End-to-End Summary & Takeaway Checklist

**Table 8.1: End-to-End Pipeline Progression on Held-Out `2017` Test (`n = 8,466`, `20.82%` Rain Rate)**

| Stage / Model | PR-AUC | ROC-AUC | Log-Loss | Brier | ECE | F1 | Key Lesson |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Dummy Always `"No"`** | `0.2082` | `0.5000` | `0.5125` | `0.1652` | `0.0169` | `0.0000` | `79.2%` accuracy masks `0%` rain detection |
| **Persistence (`RainToday`)** | `0.3324` | `0.6688` | `0.4637` | `0.1468` | `0.0126` | `0.4743` | Day-to-day weather inertia benchmark |
| **LogReg (Raw Baseline)** | `0.6725` | `0.8643` | `0.3479` | `0.1081` | `0.0126` | `0.6143` | Clean raw linear baseline doubles Persistence |
| **LogReg (Stage 4 Engineered)** | `0.7252` | `0.8908` | `0.3172` | `0.0972` | **`0.0064`** | `0.6596` | `log1p`, deltas & `Location` interactions unlock `+0.0527` |
| **LightGBM (Stage 4 Tuned)** | `0.7664` | `0.9080` | `0.2928` | `0.0901` | `0.0090` | **`0.6890`** | Independent GBDT matches tuned performance |
| **CatBoost (Stage 4 Champion)** | **`0.7686`** | **`0.9086`** | **`0.2917`** | **`0.0892`** | `0.0070` | `0.6885` | Native categoricals + Stage 4 spatial features win |

**7-Point Checklist for Spatio-Temporal Tabular ML:**

1. **Audit missingness mechanisms before imputing:** Distinguish structural sensor absences (e.g., `Sunshine` absent at `19/49` stations) from random dropouts, and preserve native `NaN`s for trees while encoding `<col>_is_missing` for linear models.
2. **Enforce calendar continuity before lagging:** Never `.shift(k)` blindly across structural calendar gaps; guard lags with `Date.diff(k).dt.days == k` and calendar-aware `.rolling("3D", on="Date")`.
3. **Split strictly chronologically:** Train (`<= 2015`), tune (`2016`), and lock all configs before touching held-out future dates (`2017`) once.
4. **Benchmark domain and linear baselines on raw cleaned features first:** Establish Meteorological Persistence and a minimal `LogisticRegression` pipeline before engineering features.
5. **Tailor features per model family and verify via ablation:** Apply `log1p` + hurdle indicators and explicit `Location` interactions for linear models, while letting GBDTs leverage raw scales and adding cross-station IDW spatial context (`nbr_Sunshine` #2 SHAP overall).
6. **Train on true class priors, tune thresholds—not `scale_pos_weight`:** Inverse class weighting ruined probability calibration (`ECE` `0.0091 → 0.1220`) without helping `PR-AUC` or `F1`; unweighted models remained tightly calibrated out-of-time (`ECE = 0.0070` in `2017`).
7. **Disaggregate final evaluation beyond one global number:** Report `PR-AUC`, calibration, regional climate slices, station parity (`42/49` wins), missing-sensor generalization (`0.7838` mean `PR-AUC` without local `Sunshine`), exact TreeSHAP drivers, and target-boundary error buckets.

### 8.4 Reproducibility Guide

To reproduce every metric, table, and figure from [weatherAUS.csv](weatherAUS.csv) inside a fresh environment matching [requirements.txt](requirements.txt):

```powershell
# 1. Install pinned modeling & interpretability stack
pip install -r requirements.txt

# 2. Generate EDA plots, split verification, baselines, Stage 0-4 ablation, tuning, and 2017 test evaluation
python scripts/01_eda.py
python scripts/02_verify_split.py
python scripts/03_baselines.py
python scripts/04_feature_engineering.py
python scripts/05_model_tuning_calibration.py
python scripts/06_final_test_evaluation.py
```

---

### Source Code & Data

- **Source Code (GitHub):** [Minhhoang2606/rain-forecasting-australia](https://github.com/Minhhoang2606/rain-forecasting-australia)
- **Dataset (Kaggle — Rain in Australia):** [jsphyg/weather-dataset-rattle-package](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package/data)
