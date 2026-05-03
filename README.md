<div align="center">

<img src="https://upload.wikimedia.org/wikipedia/commons/thumb/1/19/Spotify_logo_without_text.svg/168px-Spotify_logo_without_text.svg.png" width="80px" />

# 🎵 Spotify Popularity Prediction

### Predict how popular a song will be — before it drops.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garima0012/spotify-popularity-prediction/blob/main/notebooks/spotify_popularity.ipynb)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-189fdd?style=flat)
![LightGBM](https://img.shields.io/badge/LightGBM-Fast-02a862?style=flat)
![License: MIT](https://img.shields.io/badge/License-MIT-1DB954?style=flat)
![Status](https://img.shields.io/badge/Status-Active-1DB954?style=flat)

</div>

---

## 🎯 Overview

A machine learning pipeline that predicts a song's **Spotify popularity score (0–100)** based purely on its **audio features** — no artist name, no streams, no hype needed.

> Built with `scikit-learn`, `XGBoost`, `LightGBM`, `pandas`, and `NumPy`. Trained on thousands of real Spotify tracks.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎛️ **Audio Feature Analysis** | Tempo, energy, danceability, loudness, valence & more |
| 🧹 **Smart Preprocessing** | Auto label encoding, null handling, outlier cleanup |
| 🔧 **Feature Engineering** | Energy-dance ratio, mood score, loudness-tempo index |
| 🤖 **6 Model Comparison** | Ridge, Lasso, Random Forest, Gradient Boosting, XGBoost, LightGBM |
| 📊 **Full Evaluation** | R², MAE, RMSE, 5-Fold Cross Validation |
| 💾 **Model Persistence** | Best model auto-saved via `joblib` |
| 🚀 **One-click Colab** | Run everything in the browser, no setup needed |

---

## 🚀 Quickstart

### ▶️ Option 1 — Run in Google Colab (Recommended)

No installation needed. Click the button and run all cells:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/garima0012/spotify-popularity-prediction/blob/main/notebooks/spotify_popularity.ipynb)

---

### 💻 Option 2 — Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/garima0012/spotify-popularity-prediction.git
cd spotify-popularity-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python main.py
```

---

## 📁 Project Structure

```
spotify-popularity-prediction/
│
├── 📓 notebooks/
│   └── spotify_popularity.ipynb   ← Full Colab notebook
│
├── 🐍 src/
│   ├── data_preprocessing.py      ← Load & clean data
│   ├── feature_engineering.py     ← Create new features
│   ├── model_training.py          ← Train all models
│   ├── evaluate.py                ← Compare & save best model
│   └── predict.py                 ← Predict on new songs
│
├── 🤖 models/
│   ├── best_model.pkl             ← Saved best model
│   └── scaler.pkl                 ← Saved scaler
│
├── main.py                        ← Run full pipeline
├── requirements.txt
└── README.md
```

---

## 🎛️ Audio Features Used

| Feature | What it measures |
|---|---|
| `danceability` | How suitable for dancing (0.0 – 1.0) |
| `energy` | Intensity and activity level |
| `loudness` | Overall loudness in dB |
| `tempo` | Beats per minute (BPM) |
| `valence` | Musical positiveness / happiness |
| `acousticness` | Acoustic vs electronic feel |
| `instrumentalness` | Likelihood of no vocals |
| `speechiness` | Presence of spoken words |
| `liveness` | Presence of live audience |

---

## 🤖 Models Compared

| Model | Type |
|---|---|
| Ridge Regression | Linear |
| Lasso Regression | Linear + Regularization |
| Random Forest | Ensemble |
| Gradient Boosting | Ensemble |
| XGBoost | Boosted Trees |
| LightGBM | Fast Gradient Boosting |

> Best model is automatically selected by R² score and saved to `models/best_model.pkl`

---

## 📊 Pipeline Flow

```
Raw CSV Data
     ↓
Data Cleaning & Encoding
     ↓
Feature Engineering
     ↓
Train / Test Split (80/20)
     ↓
Train 6 Models in Parallel
     ↓
Evaluate → R², MAE, RMSE, CV Score
     ↓
Save Best Model
     ↓
Predict New Songs 🎵
```

---

## 🔮 Predict a New Song

```python
from src.predict import predict

predict({
    'danceability': 0.85,
    'energy': 0.76,
    'loudness': -4.5,
    'tempo': 128.0,
    'valence': 0.65,
    'acousticness': 0.1,
    'instrumentalness': 0.0,
    'speechiness': 0.08,
    'liveness': 0.12
})

# Output: 🎵 Predicted Popularity Score: 78.43 / 100
```

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/-Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/-Pandas-150458?style=for-the-badge&logo=pandas)
![NumPy](https://img.shields.io/badge/-NumPy-013243?style=for-the-badge&logo=numpy)
![Scikit-learn](https://img.shields.io/badge/-Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/-XGBoost-189fdd?style=for-the-badge)
![Plotly](https://img.shields.io/badge/-Plotly-3F4F75?style=for-the-badge&logo=plotly)

---

## 👩‍💻 Author

**Garima Pathania**

[![GitHub](https://img.shields.io/badge/GitHub-garima0012-181717?style=flat&logo=github)](https://github.com/garima0012)

---

## 📄 License

This project is licensed under the **MIT License**.

---

<div align="center">
  <sub>Built with ❤️ and 🎵</sub>
</div>
