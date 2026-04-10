# AI IRCTC 🚆

> **Predicting Indian Railway Train Delays & PNR Waitlist Confirmation using Machine Learning**

---

## 📁 Project Structure

```
f:\AI_IRCTC\
├── data\
│   ├── raw\            ← Downloaded Kaggle datasets (CSV)
│   └── processed\      ← Feature-engineered, model-ready data
├── notebooks\
│   ├── 01_eda.ipynb              ← Exploratory Data Analysis
│   ├── 02_feature_eng.ipynb      ← Feature engineering walkthrough
│   └── 03_model_train.ipynb      ← Model training & comparison
├── src\
│   ├── download_data.py    ← Kaggle dataset downloader
│   ├── data_loader.py      ← Load & validate datasets
│   ├── features.py         ← Feature engineering pipeline
│   ├── train_model.py      ← Train delay model (XGBoost/LightGBM)
│   └── pnr_model.py        ← PNR confirmation model
├── models\                 ← Saved .pkl model files
├── reports\figures\        ← EDA plots, confusion matrices, charts
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up Kaggle API credentials
1. Go to [kaggle.com](https://kaggle.com) → Account → **Create New API Token**
2. Save `kaggle.json` to `C:\Users\<you>\.kaggle\kaggle.json`

### 3. Download datasets
```bash
python src/download_data.py
```

### 4. Run EDA
```bash
jupyter lab notebooks/01_eda.ipynb
```

### 5. Train the delay model
```bash
python src/train_model.py
```

### 6. Train the PNR confirmation model
```bash
python src/pnr_model.py
```

---

## 📊 Datasets Used

| Model | Dataset | Records | Source |
|---|---|---|---|
| **Train Delay** | Indian Railways: Predict Train Delay | 1.5M | Kaggle Competition |
| **PNR Confirm** | ML-Powered PNR Confirmation Predictor | 30K | Kaggle Dataset |
| **Timetables** | IRCTC-TrainInfo | Full schedule | Kaggle Dataset |

---

## 🎯 Model Targets

| Task | Metric | Baseline | Target |
|---|---|---|---|
| Train Delay (>15 min late) | ROC-AUC | — | **> 0.80** |
| PNR Confirmation | Accuracy | 67.1% (IRCTC official) | **> 70%** |
| PNR Confirmation | ROC-AUC | 0.75 (IRCTC official) | **> 0.80** |

---

## 🔑 Key Features

**Delay Model:** train type, zone, season, fog flag, holiday week, delay propagation lag, route congestion, weather condition, station category, rolling stock age

**PNR Model:** waitlist number, WL ratio, days to departure, quota type, travel class, train type, booking-to-journey gap, historical confirmation rate

---

## ⚙️ Tech Stack

- **Python 3.12** — Core
- **pandas / numpy** — Data wrangling
- **scikit-learn** — Preprocessing, baseline models
- **XGBoost / LightGBM** — Primary classifiers
- **matplotlib / seaborn** — Visualizations
- **Jupyter Lab** — EDA notebooks
- **joblib** — Model serialization
- **Kaggle API** — Dataset download

---

## 📈 Reports

After training, check `reports/figures/` for:
- `cm_xgboost.png` / `cm_lightgbm.png` — Confusion matrices
- `feat_importance_xgboost.png` — Top 20 features
- `model_comparison.png` — Accuracy / AUC / F1 bar chart
- `pnr_baseline_comparison.png` — vs IRCTC official baseline

---

*Built with ❤️ for the AI IRCTC research project. March 2026.*
