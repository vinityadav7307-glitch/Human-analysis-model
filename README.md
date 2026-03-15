#  Mobile Health — Human Activity Recognition

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189?style=for-the-badge&logo=xgboost&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Classify 12 human physical activities from wearable body sensor data using Machine Learning**

[Features](#-features) · [Dataset](#-dataset) · [Models](#-models) · [Charts](#-charts--visualizations) · [Setup](#-setup--installation) · [Usage](#-usage) · [Results](#-results)

</div>

---

##  Overview

This project builds an end-to-end machine learning pipeline to classify **12 physical activities** (walking, jogging, running, cycling, etc.) from wearable sensor data collected via ankle and arm sensors. The pipeline covers data loading, exploratory analysis, sliding-window feature engineering, model training, evaluation with **24 charts**, and model persistence.

```
Sensor Data → EDA → Feature Engineering → ML Models → Evaluation → 24 Charts → Saved Model
```

---

##  Features

- ✅ **Auto-downloads** dataset via KaggleHub — no manual download needed
- ✅ **Auto-detects** CSV format, column names, and separators
- ✅ **Sliding window** feature extraction (2 sec, 50% overlap) → 132 statistical features
- ✅ **5 ML models** trained and compared
- ✅ **24 charts and graphs** covering EDA, model performance, feature importance, and more
- ✅ **Subject-independent** train/test split for realistic evaluation
- ✅ **Model saved** as `.pkl` for deployment

---

##  Dataset

| Property | Value |
|---|---|
| **Source** | [Kaggle — gaurav2022/mobile-health](https://www.kaggle.com/datasets/gaurav2022/mobile-health) |
| **File** | `mhealth_raw_data.csv` |
| **Sensors** | Ankle accelerometer · Ankle gyroscope · Arm accelerometer · Arm gyroscope |
| **Columns** | `alx, aly, alz` (ankle accel) · `glx, gly, glz` (ankle gyro) · `arx, ary, arz` (arm accel) · `grx, gry, grz` (arm gyro) · `Activity` · `subject` |
| **Sampling Rate** | 50 Hz |
| **Subjects** | Multiple volunteers |

###  Activity Classes

| ID | Activity | ID | Activity |
|:---:|---|:---:|---|
| 0 | No Activity | 7 | Arm Elevation |
| 1 | Standing | 8 | Crouching |
| 2 | Sitting | 9 | Cycling |
| 3 | Lying Down | 10 | Jogging |
| 4 | Walking | 11 | Running |
| 5 | Climbing Stairs | 12 | Jumping |
| 6 | Waist Bend | | |

---

##  Models

| Model | Type | Notes |
|---|---|---|
| **KNN** | K-Nearest Neighbors | Baseline — scaled features, k=5 |
| **Random Forest** | Ensemble (bagging) | 200 trees, feature importances |
| **Gradient Boosting** | Ensemble (boosting) | 150 estimators, lr=0.1 |
| **XGBoost** | Optimized boosting | 300 estimators, best accuracy |
| **MLP** | Neural Network | 256→128→64, ReLU, Adam, early stopping |

---

##  Charts & Visualizations

The notebook generates **24 charts** saved as PNG files:

| # | Chart | Type |
|:---:|---|---|
| 1 | Sample count per activity | Horizontal bar |
| 2 | Activity share | Pie chart |
| 3 | Raw sensor signals (3 activities × 3 sensors) | Line chart grid |
| 4 | Sensor magnitude per activity | Box plots |
| 5 | Full sensor correlation matrix | Heatmap |
| 6 | Activity distribution per subject | Stacked bar |
| 7 | Sensor value distributions | Violin plots |
| 8 | RMS feature density by activity | KDE plots |
| 9 | 2D feature scatter colored by activity | Scatter plots |
| 10 | Model accuracy & F1 comparison | Grouped bar |
| 11 | Multi-metric model comparison | Radar chart |
| 12 | Confusion matrix — counts & recall % | Dual heatmap |
| 13 | Per-class precision, recall & F1 | Grouped bar |
| 14 | Top 20 feature importances | Horizontal bar |
| 15 | Importance by sensor location | Bar chart |
| 16 | Importance by statistical type | Bar chart |
| 17 | 5-fold cross-validation accuracy | Bar + band |
| 18 | CV score distribution | Box + scatter |
| 19 | Learning curve with confidence bands | Line + fill |
| 20 | Normalized sensor RMS heatmap | Heatmap |
| 21 | Prediction confidence histogram | Histogram |
| 22 | Prediction confidence per activity | Box plot |
| 23 | Per-subject accuracy | Color-coded bar |
| 24 | Live prediction probability demo | Bar chart |

---

##  Setup & Installation

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab
- A [Kaggle account](https://www.kaggle.com) with API credentials

### 1. Clone the repository

```bash
git clone https://github.com/your-username/mhealth-activity-recognition.git
cd mhealth-activity-recognition
```

### 2. Install dependencies

```bash
pip install kagglehub scikit-learn xgboost seaborn scipy joblib jupyter
```

Or install from requirements file:

```bash
pip install -r requirements.txt
```

### 3. Set up Kaggle API key

1. Go to [kaggle.com](https://www.kaggle.com) → **Account** → **Create New API Token**
2. Download `kaggle.json`
3. Place it in the correct directory:

```bash

# Windows
mkdir %USERPROFILE%\.kaggle
copy kaggle.json %USERPROFILE%\.kaggle\kaggle.json
```

---

##  Usage

### Run the notebook

```bash
jupyter notebook mhealth_WORKING.ipynb
```

Then select **Kernel → Restart & Run All**.

The notebook will:
1. Automatically download the dataset via KaggleHub
2. Load and preprocess sensor data
3. Perform exploratory data analysis and generate charts 1–9
4. Extract sliding-window features
5. Train all 5 models
6. Generate evaluation charts 10–24
7. Save the best model as `mhealth_rf_model.pkl`

### Load the saved model for prediction

```python
import joblib
import pandas as pd

# Load
model  = joblib.load('mhealth_rf_model.pkl')
scaler = joblib.load('mhealth_scaler.pkl')

# Predict on new window
# (features must match FEATURE_COLS from training)
prediction = model.predict(new_features)
probabilities = model.predict_proba(new_features)
```

---

##  Results

Expected performance on subject-independent test split:

| Model | Accuracy | F1 Score |
|---|:---:|:---:|
| KNN (k=5) | ~79% | ~0.78 |
| Random Forest | ~92% | ~0.91 |
| Gradient Boosting | ~90% | ~0.89 |
| **XGBoost** | **~95%** | **~0.95** |
| MLP Neural Network | ~87% | ~0.86 |

> Results vary based on dataset version and train/test split.

---

##  Project Structure

```
mhealth-activity-recognition/
│
├── mhealth_WORKING.ipynb        # Main notebook — run this
├── mhealth_rf_model.pkl         # Saved Random Forest model (generated)
├── mhealth_scaler.pkl           # Saved StandardScaler (generated)
├── requirements.txt             # Python dependencies
├── README.md                    # This file
│
└── charts/                      # Generated PNG charts (24 files)
    ├── chart01_02_activity.png
    ├── chart03_signals.png
    ├── chart04_boxplots.png
    ├── chart05_correlation.png
    ├── ...
    └── chart24_demo.png
```

---

##  Feature Engineering

A **sliding window** approach is used to convert raw time-series signals into ML-ready features:

| Parameter | Value |
|---|---|
| Window size | 100 samples (2 seconds @ 50 Hz) |
| Step size | 50 samples (50% overlap) |
| Features per channel | 11 statistical features |
| Total features | `12 channels × 11 stats = 132 features` |

**Statistical features extracted per channel:**

`mean` · `std` · `min` · `max` · `median` · `range` · `RMS` · `skewness` · `kurtosis` · `energy` · `zero-crossing rate`

---

##  Requirements

```
kagglehub>=0.2.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
scipy>=1.7.0
xgboost>=1.5.0
joblib>=1.1.0
jupyter>=1.0.0
```

---

##  Next Steps

- [ ] **LSTM / CNN-LSTM** on raw signal windows for deeper temporal learning
- [ ] **SMOTE** oversampling for minority activity classes
- [ ] **Hyperparameter tuning** with GridSearchCV / Optuna
- [ ] **REST API** deployment using FastAPI + joblib
- [ ] **Streamlit dashboard** for real-time sensor activity monitoring
- [ ] **ONNX export** for edge device deployment

---

##  License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

##  Acknowledgements

- Dataset: [gaurav2022/mobile-health](https://www.kaggle.com/datasets/gaurav2022/mobile-health) on Kaggle
- Inspired by the [UCI MHEALTH Dataset](http://archive.ics.uci.edu/ml/datasets/MHEALTH+Dataset)
- Built with [scikit-learn](https://scikit-learn.org/), [XGBoost](https://xgboost.readthedocs.io/), [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)

---

