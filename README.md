# Forecasting Rain in Australia (`weatherAUS.csv`)

An end-to-end, leakage-free spatio-temporal machine learning pipeline for next-day rainfall forecasting across `49` Australian weather stations (`2007–2017`)—progressing from a Meteorological Persistence benchmark to calibrated Logistic Regression and tuned Gradient Boosted Trees (`CatBoost`, `LightGBM`, `XGBoost`, `HistGradientBoosting`).

**[Read the Full Technical Article (`article.md`)](article.md)**

---

## Held-Out `2017` Test Results (`n = 8,466`, `20.82%` Rain Rate)

All models were trained once on `<= 2016` (`n = 133,727`) using hyperparameters, calibration choices, and decision thresholds locked strictly on `2016` validation:

| Model | Locked Thresh | PR-AUC | ROC-AUC | Log-Loss | Brier | ECE (10 bins) | F1 | MCC | Accuracy |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dummy Always `"No"`** | `0.500` | `0.2082` | `0.5000` | `0.5125` | `0.1652` | `0.0169` | `0.0000` | `0.0000` | `0.7918` |
| **Persistence (`RainToday`)** | `0.400` | `0.3324` | `0.6688` | `0.4637` | `0.1468` | `0.0126` | `0.4743` | `0.3325` | `0.7764` |
| **LogReg (Raw)** | `0.300` | `0.6725` | `0.8643` | `0.3479` | `0.1081` | `0.0126` | `0.6143` | `0.5088` | `0.8336` |
| **LogReg (Stage 4)** | `0.370` | `0.7262` | `0.8910` | `0.3170` | `0.0971` | `0.0075` | `0.6590` | `0.5706` | `0.8594` |
| **LightGBM (Stage 4)** | `0.340` | `0.7664` | `0.9080` | `0.2928` | `0.0901` | `0.0090` | **`0.6890`** | **`0.6042`** | `0.8659` |
| **CatBoost (Stage 4)** | `0.355` | **`0.7686`** | **`0.9086`** | **`0.2917`** | **`0.0892`** | **`0.0070`** | `0.6885` | `0.6041` | **`0.8665`** |

---

## Repository Structure

```text
.
├── article.md                     # Full 8-section technical article & figures
├── README.md                      # Repository overview & quickstart
├── requirements.txt               # Pinned Python dependencies
├── weatherAUS.csv                 # Australian Bureau of Meteorology dataset (145,460 rows)
├── src/
│   ├── __init__.py
│   ├── data_prep.py               # Core cleaning, 49-station climate zones & chronological split
│   ├── features.py                # Wind vectors, gap-safe Method A lags, 3D rolling & IDW neighbors
│   └── metrics.py                 # PR-AUC, ROC-AUC, Log-Loss, Brier, F1/MCC & group evaluation
├── scripts/
│   ├── 01_eda.py                  # Section 2 EDA figures & calendar gap audit
│   ├── 02_verify_split.py         # Section 3 chronological split verification
│   ├── 03_baselines.py            # Section 4 Persistence, raw LogReg & default HGB baselines
│   ├── 04_feature_engineering.py  # Section 5 controlled Stage 0-4 ablation
│   ├── 05_model_tuning_calibration.py # Section 6 5-family tuning, OOF calibration & class-weight check
│   └── 06_final_test_evaluation.py    # Section 7 2017 evaluation, regional slices, TreeSHAP & error analysis
├── figures/                       # 14 publication figures referenced in article.md
└── results/                       # Experiment tables & locked model configs (JSON/CSV)
```

---

## Reproducibility Quickstart

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Reproduce all EDA visuals, ablations, model tuning, and 2017 test results
python scripts/01_eda.py
python scripts/02_verify_split.py
python scripts/03_baselines.py
python scripts/04_feature_engineering.py
python scripts/05_model_tuning_calibration.py
python scripts/06_final_test_evaluation.py
```

---

## Data Source

- **Kaggle — Rain in Australia (`weatherAUS.csv`):** [jsphyg/weather-dataset-rattle-package](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package/data)
