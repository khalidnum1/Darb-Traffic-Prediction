"""Darb 'plan ahead': expected speed days or weeks ahead, from the calendar only.

There are no live readings for a future date, so this model only knows the day type (weekday, Sunday or
holiday), the time of day and the month, plus each sensor's usual speed at that day type and time.
Used by train.py (training and testing) and app.py (the Plan ahead tab).
"""
import numpy as np
import pandas as pd

CITY_HOLIDAYS = {515, 1109}            # Madrid city holidays (month*100 + day): San Isidro, La Almudena
FEATURES = ["usual_speed", "free_flow_speed", "sin_hour", "cos_hour", "day_type", "holiday", "sin_month", "cos_month"]


def holiday_flags(times):
    times = pd.DatetimeIndex(times)
    try:
        import holidays
        national = holidays.Spain(subdiv="MD", years=sorted(set(times.year)))
    except ImportError:
        print("Note: 'holidays' package not installed, so only Madrid city holidays are marked")
        national = {}
    return np.array([t.date() in national or t.month * 100 + t.day in CITY_HOLIDAYS for t in times])


def day_type(times):
    """0 = Monday ... 5 = Saturday, 6 = Sunday or public holiday (traffic on holidays looks like a Sunday)."""
    times = pd.DatetimeIndex(times)
    return np.where(holiday_flags(times), 6, times.weekday)


def _key(times):
    times = pd.DatetimeIndex(times)
    return [day_type(times), times.hour, times.minute]


def usual_speed_table(speed, train_mask):
    """Each sensor's average speed per day type and 15-minute slot, from training data only."""
    tr = speed[train_mask]
    table = tr.groupby(_key(tr.index)).mean()
    table.index.names = ["day_type", "hour", "minute"]
    # day types never seen in training (e.g. no holiday yet) fall back to the sensor's average for that time
    full = pd.MultiIndex.from_product([range(7), range(24), [0, 15, 30, 45]], names=table.index.names)
    by_time = tr.groupby([tr.index.hour, tr.index.minute]).mean()
    table = table.reindex(full)
    fill = by_time.reindex(pd.MultiIndex.from_arrays([full.get_level_values(1), full.get_level_values(2)]))
    fill.index = full
    return table.fillna(fill)


def features(times, table, free_flow):
    """Array (time, sensor, feature) in the order of FEATURES."""
    times = pd.DatetimeIndex(times)
    n = table.shape[1]
    rep = lambda v: np.repeat(np.asarray(v, dtype="float32")[:, None], n, axis=1)
    usual = table.reindex(pd.MultiIndex.from_arrays(_key(times))).values.astype("float32")
    hour = times.hour + times.minute / 60
    month = times.month - 1
    feats = [usual, np.repeat(np.asarray(free_flow, dtype="float32")[None, :], len(times), axis=0),
             rep(np.sin(2 * np.pi * hour / 24)), rep(np.cos(2 * np.pi * hour / 24)),
             rep(day_type(times)), rep(holiday_flags(times)),
             rep(np.sin(2 * np.pi * month / 12)), rep(np.cos(2 * np.pi * month / 12))]
    return np.stack(feats, axis=-1)
