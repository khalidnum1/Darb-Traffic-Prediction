"""Darb model architectures: baselines, Linear Regression, XGBoost, LSTM and GRU."""
import numpy as np
import tensorflow as tf
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


# ---------- baselines (no training) ----------
def naive(speed_now):
    """'Speed stays the same': the forecast for any horizon is the speed now."""
    return speed_now


def historical_average(usual_speed_at_target):
    """The sensor's usual speed at the target time of day (learned from training data)."""
    return usual_speed_at_target


# ---------- tabular models ----------
def _to_float64(X):
    return np.asarray(X, dtype="float64")


def linear_regression():
    # float64 + scaling + a tiny ridge penalty: the speed-difference feature is an exact
    # combination of two lags, which makes plain least squares unstable on some library versions
    return make_pipeline(FunctionTransformer(_to_float64), StandardScaler(), Ridge(alpha=1.0))


def xgboost_model(device="cpu"):
    return xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=8, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", device=device,
                            early_stopping_rounds=50, eval_metric="mae")


def calendar_model(device="cpu"):
    """Plan ahead (days ahead): XGBoost on calendar features only. Shallower trees, as there is less to learn."""
    return xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", device=device,
                            early_stopping_rounds=50, eval_metric="mae")


def xgboost_device():
    """'cuda' when an NVIDIA GPU is visible (e.g. Colab T4), else 'cpu'."""
    import shutil
    import subprocess
    if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0:
        return "cuda"
    return "cpu"


# ---------- recurrent models ----------
def _recurrent(layer, window, n_features, out_steps, units=64):
    model = tf.keras.Sequential([
        tf.keras.Input((window, n_features)),
        layer(units, return_sequences=True),
        layer(units),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(out_steps),
    ])
    # MAE loss: matches the main metric and is less pulled by rare sensor glitches than MSE
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae")
    return model


def lstm_model(window, n_features, out_steps):
    return _recurrent(tf.keras.layers.LSTM, window, n_features, out_steps)


def gru_model(window, n_features, out_steps):
    return _recurrent(tf.keras.layers.GRU, window, n_features, out_steps)
