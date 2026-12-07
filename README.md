<p align="center">
  <img src="assets/darb_logo.png" alt="Darb logo" width="220">
</p>

<h1 align="center">Darb: AI-Based Traffic Congestion Prediction</h1>

<p align="center">
  Forecasting road speed 15, 30 and 60 minutes ahead, and for any future date, from 13 months of real traffic sensor data.<br>
  Senior Project II · B.Sc. Data Science · College of Computing and Informatics, Saudi Electronic University
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-LSTM%20%7C%20GRU-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-GPU-189AB4">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-Ridge-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white">
</p>

---

## The problem

Navigation apps are very good at showing traffic **now**. They are much less useful when you need to plan **ahead**:

- a **logistics company** planning tomorrow's delivery routes,
- a **traveller** with a flight at 12:00 in two days,
- a **road planner** who needs to know which roads are congested most often, and when.

**Darb** (درب, "the path") predicts how fast traffic will move on every road sensor and shows it on a map where each road is **green, yellow or red**.

## What Darb does

| Feature | Description |
|---|---|
| **Short-term forecast** | Speed on each of 335 sensors 15, 30 and 60 minutes ahead, from the last 3 hours of readings |
| **Plan ahead** | Expected traffic for **any future date and time**, from the calendar (day type, time, month, public holidays) |
| **Trip planner** | Pick *From* and *To*; the driving route is coloured by the expected speed on the roads it passes |
| **Best time to travel** | Expected average speed through the day, with the best time to leave and the time to avoid |
| **Congestion hotspots** | Which days, hours and roads are congested most often, for road planners |
| **User and admin views** | A simple page for everyone; model comparison and technical pages behind an admin sign-in |

<p align="center">
  <img src="docs/images/dashboard_user_view.png" alt="Darb dashboard, user view" width="49%">
  <img src="docs/images/best_time_and_hotspots.png" alt="Best time to travel and congestion hotspots" width="49%">
</p>

## Data

Open data from the **Madrid City Council** ([datos.madrid.es](https://datos.madrid.es)): speed, flow and occupancy every 15 minutes from the sensors on the **M-30 ring road**.

| | Raw | After cleaning |
|---|---|---|
| Period | Jan 2025 to Jan 2026 (13 months) | same |
| Size | ~11 GB of CSV, ~180 million rows | 12.7 million speed readings |
| Sensors | 4,826 | **335** (M-30 / C-30 speed sensors with ≥ 80% of readings) |
| Missing values | many (zeros, negative and extreme speeds) | **0** |

**Cleaning pipeline** (`data_preprocessing.py`): keep speed sensors with a location → 15-minute grid → speed ≤ 0 becomes missing → drop sensors with < 80% readings → **split by date (70 / 10 / 20)** → remove outliers (> 4 std) → fill gaps up to 1 hour by interpolation and longer gaps with the sensor's usual value → free-flow speed = 85th percentile.

Every statistic (outlier limits, usual speeds, scaling) is learned **from the training period only**, so there is no data leakage.

**Traffic colour** = speed ÷ free-flow speed: 🟢 ≥ 75% · 🟡 50–75% · 🔴 < 50% (congested).

## Models

| Model | Type | Idea |
|---|---|---|
| Naive | Baseline | The speed stays the same |
| Historical average | Baseline | The usual speed for that sensor, day type and time |
| Linear Regression | Statistical | Ridge regression on lag, flow, occupancy and time features |
| XGBoost | Gradient-boosted trees | One model per horizon, GPU training |
| **LSTM** | Deep learning | 2 × 64 LSTM layers over a 3-hour window, predicts 4 steps at once |
| **GRU** | Deep learning | Same network with GRU layers (lighter) |
| Calendar XGBoost | Gradient-boosted trees | Calendar features only, for days-ahead forecasts |

## Results

All models were tested on the same **unseen test period (13 Nov 2025 to 31 Jan 2026)**.

| Model | MAE 15 min | MAE 30 min | MAE 60 min | Colour accuracy 60 min | Macro F1 60 min |
|---|---|---|---|---|---|
| Naive | 4.15 | 4.98 | 6.29 | 84.9% | 0.621 |
| Historical average | 5.59 | 5.59 | 5.59 | 86.1% | 0.604 |
| Linear Regression | 4.03 | 4.62 | 5.19 | 86.8% | 0.634 |
| XGBoost | 3.61 | 4.07 | 4.50 | 88.5% | 0.678 |
| **LSTM** | 3.52 | **3.92** | **4.35** | **89.2%** | **0.694** |
| GRU | **3.51** | 3.93 | 4.38 | 89.1% | 0.692 |

*MAE in km/h, lower is better.*

- **LSTM is 31% more accurate than the Naive baseline one hour ahead** (4.35 vs 6.29 km/h).
- GRU matches the LSTM with a lighter network; XGBoost is close behind and needs no GPU.
- **Days ahead**, the calendar model reaches about 5.4 km/h, similar to the usual-speed table.
- **Limitation:** congestion is rare (≈ 6% of readings), and the LSTM catches about 56% of congested cases one hour ahead.

<p align="center">
  <img src="docs/images/model_mae_comparison.png" alt="MAE by model and horizon" width="49%">
  <img src="docs/images/forecast_vs_real.png" alt="LSTM forecast vs real speed for one sensor" width="49%">
</p>

## Project structure

```
Darb/
├── data_preprocessing.py   raw Madrid ZIPs → clean sensor × time tables, split by date
├── models.py               Naive, Historical average, Linear Regression, XGBoost, LSTM, GRU, calendar model
├── train.py                features, training, testing on the test period, saving models and forecasts
├── plan_ahead.py           day types, public holidays and calendar features for days-ahead forecasts
├── app.py                  Streamlit dashboard (map, trip planner, best time, hotspots, model comparison)
├── run_in_colab.ipynb      runs every step on a Google Colab GPU
├── run_all.bat             runs everything on a Windows PC
├── requirements.txt
├── assets/                 logos
├── data/raw/               put the Madrid ZIP files here (not included)
└── results/model_scores.csv
```

## How to run

**1. Get the data.** From [datos.madrid.es](https://datos.madrid.es) download the monthly historical traffic files (`*transporte-ptomedida-historico*.zip`) and the sensor locations (`pmed_ubicacion_*.zip`), and put them in `data/raw/`.

**2a. On Google Colab (recommended).** Open `run_in_colab.ipynb`, choose a T4 GPU and run all cells. It cleans the data, trains all models (about 35–45 minutes) and opens the dashboard.

**2b. On your own computer.**
```bash
pip install -r requirements.txt
python data_preprocessing.py --raw data/raw --out data/processed
python train.py --data data/processed --out results --epochs 30 --stride 2
streamlit run app.py
```

The admin password is read from the `DARB_ADMIN_PASSWORD` environment variable. Set your own before running the dashboard.

## Future work

- Weather and event data as extra inputs
- Better detection of congestion (class weights or a dedicated classifier for the red class)
- Graph neural networks and transformer models that use the links between neighbouring sensors
- Live data from the Madrid real-time feed and permanent hosting
- Applying Darb to Saudi cities such as Riyadh once open sensor data is available, with an Arabic interface

## Team

- Abdulmajeed Alshwairekh
- Khaled Alqahtani
- Khalid Alhamalawi
- Ahmed Aldakheel
- Saleem Hamoud Alsaud

**Supervisor:** Dr. Abdullah Albarakati

## Acknowledgements

Traffic data: Ayuntamiento de Madrid, Portal de datos abiertos. Routes: OpenStreetMap / OSRM. Public holidays: the `holidays` Python package.
