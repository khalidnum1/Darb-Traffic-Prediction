"""Darb training and evaluation: trains every model, scores it on the test period, saves it.

Usage:
    python train.py --data data/processed --out results --models all --epochs 30

Outputs:
    saved_models/          linreg_*.pkl, xgboost_*.json, lstm.keras, gru.keras, calendar.json
    <out>/model_scores.csv MAE, RMSE, colour accuracy per model and horizon
    <out>/<model>_test_forecasts.parquet   forecasts on the test period (read by app.py)
    <out>/usual_speed.parquet              usual speed per sensor, day type and time (Plan ahead tab)
"""
import argparse
import json
import os
import time
from functools import reduce

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

import models
import plan_ahead

HORIZONS = {15: 1, 30: 2, 60: 4}      # minutes ahead -> 15-minute steps
WINDOW = 12                           # recurrent models look back 12 steps = 3 hours
ALL_MODELS = ["naive", "historical_average", "linear_regression", "xgboost", "lstm", "gru", "calendar"]
NAMES = {"naive": "Naive", "historical_average": "Historical average", "linear_regression": "Linear Regression",
         "xgboost": "XGBoost", "lstm": "LSTM", "gru": "GRU", "calendar": "Calendar XGBoost"}


# ---------- data ----------
def load(data_dir):
    speed = pd.read_parquet(f"{data_dir}/speed.parquet")
    flow = pd.read_parquet(f"{data_dir}/flow.parquet")
    occ = pd.read_parquet(f"{data_dir}/occupancy.parquet")
    sensors = pd.read_csv(f"{data_dir}/sensors.csv")
    sensors["id"] = sensors["id"].astype(str)
    sensors = sensors.set_index("id").loc[speed.columns]
    with open(f"{data_dir}/meta.json") as f:
        meta = json.load(f)
    t = speed.index
    split = np.where(t < pd.Timestamp(meta["train_end"]), "train",
                     np.where(t < pd.Timestamp(meta["val_end"]), "val", "test"))
    return speed, flow, occ, sensors, split


def lag(a, l):
    if l == 0:
        return a.copy()
    out = np.full_like(a, np.nan)
    out[l:] = a[:-l]
    return out


def lead(a, k):
    out = np.full_like(a, np.nan)
    out[:-k] = a[k:]
    return out


class Dataset:
    def __init__(self, speed, flow, occ, sensors, split):
        self.times, self.ids, self.split = speed.index, speed.columns, split
        self.S, self.F, self.O = (x.values.astype("float32") for x in (speed, flow, occ))
        self.T, self.N = self.S.shape
        self.ff = sensors["free_flow_speed"].values.astype("float32")
        train = split == "train"
        key = lambda idx: [idx.weekday >= 5, idx.hour, idx.minute]
        typical = speed[train].groupby(key(self.times[train])).mean()
        self.HIST = typical.reindex(pd.MultiIndex.from_arrays(key(self.times))).values.astype("float32")
        self.f_max = self.F[train].max(axis=0) + 1                    # scaling learned on training data only
        hour = (self.times.hour + self.times.minute / 60).values
        self.sin, self.cos = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        self.weekend = (self.times.weekday >= 5).astype("float32")

    def rep(self, v):
        return np.repeat(np.asarray(v, dtype="float32")[:, None], self.N, axis=1)

    # tabular features for Linear Regression / XGBoost
    def tabular(self, k):
        feats = [lag(self.S, l) for l in range(8)] + [self.S - lag(self.S, 1)]
        feats += [lag(self.F, l) for l in range(4)] + [lag(self.O, l) for l in range(4)]
        feats += [self.rep(np.roll(self.sin, -k)), self.rep(np.roll(self.cos, -k)), self.rep(np.roll(self.weekend, -k))]
        feats += [np.repeat(self.ff[None, :], self.T, axis=0), lead(self.HIST, k)]
        X, y = np.stack(feats, axis=-1), lead(self.S, k)
        target_split = np.roll(self.split, -k)
        out = {}
        for part in ["train", "val", "test"]:
            rows = (target_split == part) & (np.arange(self.T) >= 7) & (np.arange(self.T) < self.T - k)
            t_idx = np.repeat(np.where(rows)[0], self.N)
            s_idx = np.tile(np.arange(self.N), rows.sum())
            Xp, yp = X[rows].reshape(-1, X.shape[-1]), y[rows].reshape(-1)
            ok = ~np.isnan(Xp).any(1) & ~np.isnan(yp)
            out[part] = dict(X=Xp[ok], y=yp[ok], t=t_idx[ok], s=s_idx[ok],
                             naive=self.S[rows].reshape(-1)[ok], hist=lead(self.HIST, k)[rows].reshape(-1)[ok])
        return out

    # sliding windows for LSTM / GRU: last 12 steps -> next 4 steps
    def windows(self, part, stride=1):
        out_steps = max(HORIZONS.values())
        feat = np.stack([self.S / self.ff, self.F / self.f_max, self.O / 100,
                         self.rep(self.sin), self.rep(self.cos), self.rep(self.weekend),
                         lead(self.HIST, out_steps) / self.ff], axis=-1).astype("float32")
        target = self.S / self.ff
        Xs, Ys, Ts = [], [], []
        for t in range(WINDOW - 1, self.T - out_steps, stride):
            if self.split[t + 1] != part or self.split[t + out_steps] != part:
                continue
            Xs.append(feat[t - WINDOW + 1:t + 1].transpose(1, 0, 2))
            Ys.append(target[t + 1:t + 1 + out_steps].T)
            Ts.append(t)
        return np.concatenate(Xs), np.concatenate(Ys), np.array(Ts)


# ---------- scoring ----------
def colour(speed, ff):
    r = speed / ff
    return np.select([r >= 0.75, r >= 0.50], [0, 1], 2)        # 0 Green, 1 Yellow, 2 Red


def score(pred, true, ff):
    err = pred - true
    red = colour(true, ff) == 2
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "Colour acc %": float(100 * (colour(pred, ff) == colour(true, ff)).mean()),
            "Red recall %": float(100 * ((colour(pred, ff) == 2) & red).sum() / max(red.sum(), 1))}


# ---------- main ----------
def main(data_dir, out_dir, model_dir, chosen, epochs, stride):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    ds = Dataset(*load(data_dir))
    print(f"{ds.T} time steps x {ds.N} sensors")
    results, forecasts = [], {m: [] for m in chosen}

    def record(model, mins, pred, part):
        results.append({"model": NAMES[model], "horizon": f"{mins} min", **score(pred, part["y"], ds.ff[part["s"]])})
        if mins == "days":
            results[-1]["horizon"] = "days ahead"
            return
        forecasts[model].append(pd.DataFrame({"issued_at": ds.times[part["t"]], "sensor_id": ds.ids[part["s"]],
                                              f"pred_{mins}min": pred.round(1), f"actual_{mins}min": part["y"].round(1)}))

    tabular_models = [m for m in chosen if m in ("naive", "historical_average", "linear_regression", "xgboost")]
    if tabular_models:
        device = models.xgboost_device()
        for mins, k in HORIZONS.items():
            d = ds.tabular(k)
            te = d["test"]
            if "naive" in chosen:
                record("naive", mins, models.naive(te["naive"]), te)
            if "historical_average" in chosen:
                record("historical_average", mins, models.historical_average(te["hist"]), te)
            if "linear_regression" in chosen:
                lr = models.linear_regression().fit(d["train"]["X"], d["train"]["y"])
                record("linear_regression", mins, lr.predict(te["X"]), te)
                joblib.dump(lr, f"{model_dir}/linreg_{mins}min.pkl")
            if "xgboost" in chosen:
                t0 = time.time()
                xg = models.xgboost_model(device)
                xg.fit(d["train"]["X"], d["train"]["y"], eval_set=[(d["val"]["X"], d["val"]["y"])], verbose=False)
                record("xgboost", mins, xg.predict(te["X"]), te)
                xg.save_model(f"{model_dir}/xgboost_{mins}min.json")
                print(f"XGBoost {mins} min: {xg.best_iteration} trees, {time.time() - t0:.0f}s ({device})")

    recurrent = [m for m in chosen if m in ("lstm", "gru")]
    if recurrent:
        print("GPU:", tf.config.list_physical_devices("GPU"))
        Xtr, Ytr, _ = ds.windows("train", stride)
        Xva, Yva, _ = ds.windows("val")
        Xte, Yte, Tte = ds.windows("test")
        ff_te = np.tile(ds.ff, len(Tte))
        for name in recurrent:
            tf.random.set_seed(0)
            build = models.lstm_model if name == "lstm" else models.gru_model
            net = build(WINDOW, Xtr.shape[-1], Ytr.shape[-1])
            stop = tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)
            t0 = time.time()
            net.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=epochs, batch_size=1024, callbacks=[stop], verbose=2)
            net.save(f"{model_dir}/{name}.keras")
            print(f"{NAMES[name]} trained in {time.time() - t0:.0f}s")
            P = net.predict(Xte, batch_size=4096, verbose=0) * ff_te[:, None]
            Y = Yte * ff_te[:, None]
            part = {"t": np.repeat(Tte, ds.N), "s": np.tile(np.arange(ds.N), len(Tte))}
            for mins, k in HORIZONS.items():
                part["y"] = Y[:, k - 1]
                record(name, mins, P[:, k - 1], part)

    # plan ahead: days or weeks ahead, calendar only (no recent readings)
    if "calendar" in chosen:
        speed_df = pd.DataFrame(ds.S, index=ds.times, columns=ds.ids)
        table = plan_ahead.usual_speed_table(speed_df, ds.split == "train")
        table.reset_index().to_parquet(f"{out_dir}/usual_speed.parquet", index=False)
        X = plan_ahead.features(ds.times, table, ds.ff)
        d = {}
        for part in ["train", "val", "test"]:
            rows = np.where(ds.split == part)[0]
            Xp, yp = X[rows].reshape(-1, X.shape[-1]), ds.S[rows].reshape(-1)
            ok = ~np.isnan(Xp).any(1) & ~np.isnan(yp)
            d[part] = dict(X=Xp[ok], y=yp[ok], s=np.tile(np.arange(ds.N), len(rows))[ok])
        te = d["test"]
        record("historical_average", "days", te["X"][:, 0], te)      # usual speed for that day type and time
        cal = models.calendar_model(models.xgboost_device())
        cal.fit(d["train"]["X"], d["train"]["y"], eval_set=[(d["val"]["X"], d["val"]["y"])], verbose=False)
        record("calendar", "days", cal.predict(te["X"]), te)
        cal.save_model(f"{model_dir}/calendar.json")
        print(f"Calendar XGBoost (days ahead): {cal.best_iteration} trees")

    for m, frames in forecasts.items():
        if frames:
            fc = reduce(lambda a, b: a.merge(b, on=["issued_at", "sensor_id"], how="inner"), frames)
            fc.to_parquet(f"{out_dir}/{m}_test_forecasts.parquet", index=False)
    res = pd.DataFrame(results)
    res.to_csv(f"{out_dir}/model_scores.csv", index=False)
    print(res.pivot(index="model", columns="horizon", values="MAE").round(2).fillna("").to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", default="results")
    p.add_argument("--model-dir", default="saved_models")
    p.add_argument("--models", default="all", help="comma list of: " + ",".join(ALL_MODELS))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--stride", type=int, default=1, help="use every Nth training window (saves memory)")
    a = p.parse_args()
    chosen = ALL_MODELS if a.models == "all" else [m.strip() for m in a.models.split(",")]
    main(a.data, a.out, a.model_dir, chosen, a.epochs, a.stride)
