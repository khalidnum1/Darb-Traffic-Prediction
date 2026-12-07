"""Darb data pipeline: raw Madrid traffic files -> clean sensor x time tables.

Usage:
    python data_preprocessing.py --raw data/raw --out data/processed                 # Madrid
    python data_preprocessing.py --raw data/raw --out data/processed --city "Los Angeles" --speed-unit mph

Inputs in --raw, Madrid (found automatically):
    *transporte-ptomedida-historico*.zip   one or more monthly traffic files (datos.madrid.es)
    pmed_ubicacion_*.zip                   sensor locations (shapefile in a zip)

Inputs in --raw, any other city (used when no Madrid files are there):
    readings: either *.h5 (wide table: rows = time, columns = sensor id, values = speed; e.g. METR-LA,
              PEMS-BAY) or *.csv with columns time, sensor_id, speed and optionally flow, occupancy
    locations: a .csv whose name contains "location" or "sensor", with columns sensor_id (or id),
               latitude/lat and longitude/lon/lng (optional: name)
    Readings at any interval (e.g. 5 min) are averaged to 15 min. Missing flow/occupancy is set to 0.

Outputs in --out:
    speed.parquet, flow.parquet, occupancy.parquet   rows = 15-min time steps, columns = sensor id
    sensors.csv                                      id, name, lat, lon, free_flow_speed
    meta.json                                        time range and chronological split dates
"""
import argparse
import glob
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd

SPEED_TYPES = {"M30", "C30"}           # sensor types that measure speed
MIN_PRESENT = 0.80                     # keep sensors with >= 80% speed readings
SPLIT = (0.70, 0.10, 0.20)             # train / validation / test, by time


def load_locations(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "pmed_ubicacion_*.zip")))
    if not files:
        raise FileNotFoundError(f"No pmed_ubicacion_*.zip in {raw_dir}")
    loc = gpd.read_file(f"zip://{files[-1]}")
    loc = (pd.DataFrame(loc.drop(columns="geometry"))
           .rename(columns={"ID": "id", "NOMBRE": "name", "LATITUD": "lat", "LONGITUD": "lon"}))
    loc["id"] = loc["id"].astype(int)
    return loc[["id", "name", "lat", "lon"]].drop_duplicates("id")


def load_readings(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "*transporte-ptomedida-historico*.zip")))
    if not files:
        raise FileNotFoundError(f"No *transporte-ptomedida-historico*.zip in {raw_dir}")
    parts = []
    for path in files:
        print(f"reading {os.path.basename(path)}")
        for chunk in pd.read_csv(path, sep=";", chunksize=2_000_000,
                                 usecols=["id", "fecha", "tipo_elem", "intensidad", "ocupacion", "vmed"]):
            parts.append(chunk[chunk["tipo_elem"].isin(SPEED_TYPES)])
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["fecha"])
    for c in ["intensidad", "ocupacion", "vmed"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.rename(columns={"intensidad": "flow", "ocupacion": "occupancy", "vmed": "speed"})


# ---------- any other city ----------
def _pick(cols, *names):
    low = {c.lower(): c for c in cols}
    return next((low[n] for n in names if n in low), None)


def load_generic_locations(raw_dir):
    files = [f for f in glob.glob(os.path.join(raw_dir, "*.csv"))
             if any(w in os.path.basename(f).lower() for w in ("location", "sensor"))]
    if not files:
        raise FileNotFoundError(f"No sensor location .csv (name containing 'location' or 'sensor') in {raw_dir}")
    loc = pd.read_csv(files[0])
    id_c, lat_c = _pick(loc.columns, "sensor_id", "id"), _pick(loc.columns, "latitude", "lat")
    lon_c, name_c = _pick(loc.columns, "longitude", "lon", "lng"), _pick(loc.columns, "name")
    if not (id_c and lat_c and lon_c):
        raise ValueError(f"{files[0]} needs columns sensor_id, latitude, longitude; found {list(loc.columns)}")
    out = pd.DataFrame({"id": loc[id_c].astype(str), "lat": loc[lat_c], "lon": loc[lon_c]})
    out["name"] = loc[name_c].astype(str) if name_c else "Sensor " + out["id"]
    return out[["id", "name", "lat", "lon"]].drop_duplicates("id"), files[0]


def load_generic_readings(raw_dir, skip):
    h5 = sorted(glob.glob(os.path.join(raw_dir, "*.h5")))
    if h5:
        print(f"reading {os.path.basename(h5[0])}")
        speed = pd.read_hdf(h5[0])
        speed.index, speed.columns = pd.to_datetime(speed.index), speed.columns.astype(str)
        wide = {"speed": speed}
    else:
        files = [f for f in sorted(glob.glob(os.path.join(raw_dir, "*.csv"))) if f != skip]
        if not files:
            raise FileNotFoundError(f"No readings (*.h5 or *.csv) in {raw_dir}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        cols = {k: _pick(df.columns, *n) for k, n in {"time": ("time", "timestamp", "datetime", "date"),
                "id": ("sensor_id", "id"), "speed": ("speed",), "flow": ("flow", "volume"),
                "occupancy": ("occupancy", "occ")}.items()}
        if not (cols["time"] and cols["id"] and cols["speed"]):
            raise ValueError(f"Readings need columns time, sensor_id, speed; found {list(df.columns)}")
        df = df.rename(columns={v: k for k, v in cols.items() if v})
        df["time"], df["id"] = pd.to_datetime(df["time"]), df["id"].astype(str)
        wide = {c: df.pivot_table(index="time", columns="id", values=c, aggfunc="mean")
                for c in ["speed", "flow", "occupancy"] if c in df}
    wide["speed"] = wide["speed"].where(wide["speed"] > 0)       # 0 = no reading, as in Madrid
    wide = {k: v.resample("15min").mean() for k, v in wide.items()}
    for c in ["flow", "occupancy"]:
        wide.setdefault(c, pd.DataFrame(0.0, index=wide["speed"].index, columns=wide["speed"].columns))
    return {k: v.reindex(columns=wide["speed"].columns) for k, v in wide.items()}


def to_grid(df):
    """Sensor x 15-minute grid. A speed of 0 means 'no vehicles measured', so it becomes missing."""
    index = pd.date_range(df["time"].min(), df["time"].max(), freq="15min")
    wide = {c: df.pivot_table(index="time", columns="id", values=c, aggfunc="mean").reindex(index)
            for c in ["speed", "flow", "occupancy"]}
    wide["speed"] = wide["speed"].where(wide["speed"] > 0)
    return wide


def split_dates(index):
    n = len(index)
    train_end = index[int(n * SPLIT[0])]
    val_end = index[int(n * (SPLIT[0] + SPLIT[1]))]
    return train_end, val_end


def clean(w, train_mask):
    """Outliers (> 4 std, from training data) -> missing; gaps <= 1 h interpolated; longer gaps
    filled with the sensor's usual value for that time of day (learned from training data)."""
    mean, std = w[train_mask].mean(), w[train_mask].std()
    w = w.where(~(((w - mean) / std).abs() > 4))
    w = w.interpolate(limit=4, limit_area="inside")
    key = lambda idx: [idx.weekday >= 5, idx.hour, idx.minute]
    typical = w[train_mask].groupby(key(w.index[train_mask])).mean()
    fill = typical.reindex(pd.MultiIndex.from_arrays(key(w.index)))
    fill.index = w.index
    return w.fillna(fill).ffill().bfill()


def main(raw_dir, out_dir, city=None, speed_unit="kmh"):
    os.makedirs(out_dir, exist_ok=True)
    if glob.glob(os.path.join(raw_dir, "*transporte-ptomedida-historico*.zip")):
        city = city or "Madrid"
        loc = load_locations(raw_dir)
        df = load_readings(raw_dir)
        df = df[df["id"].isin(loc["id"])]
        wide = to_grid(df)
    else:
        city = city or "Unknown city"
        loc, loc_file = load_generic_locations(raw_dir)
        wide = load_generic_readings(raw_dir, skip=loc_file)
        ids = [c for c in wide["speed"].columns if c in set(loc["id"])]
        print(f"{len(ids)} of {wide['speed'].shape[1]} sensors have a location")
        wide = {k: v[ids] for k, v in wide.items()}
    if speed_unit == "mph":
        wide["speed"] = wide["speed"] * 1.609344                 # everything downstream is km/h

    present = wide["speed"].notna().mean()
    keep = present[present >= MIN_PRESENT].index
    wide = {k: v[keep] for k, v in wide.items()}

    train_end, val_end = split_dates(wide["speed"].index)
    train_mask = wide["speed"].index < train_end
    wide = {k: clean(v, train_mask) for k, v in wide.items()}
    ok = [c for c in keep if all(wide[k][c].notna().all() for k in wide)]
    wide = {k: v[ok] for k, v in wide.items()}

    sensors = loc.set_index("id").loc[ok].reset_index()
    sensors["free_flow_speed"] = wide["speed"][train_mask].quantile(0.85).values   # training data only

    for k, v in wide.items():
        v.columns = v.columns.astype(str)
        v.to_parquet(os.path.join(out_dir, f"{k}.parquet"))
    sensors.to_csv(os.path.join(out_dir, "sensors.csv"), index=False)
    meta = {"start": str(wide["speed"].index[0]), "end": str(wide["speed"].index[-1]),
            "train_end": str(train_end), "val_end": str(val_end), "sensors": len(ok),
            "step_minutes": 15, "city": city}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--city", default=None, help="name shown on the dashboard (default: Madrid for Madrid files)")
    p.add_argument("--speed-unit", default="kmh", choices=["kmh", "mph"], help="unit of the raw speed values")
    a = p.parse_args()
    main(a.raw, a.out, a.city, a.speed_unit)
