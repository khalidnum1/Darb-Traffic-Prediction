"""Darb dashboard.

Users (no login): Overview map (expected traffic for any date, trip planner, best time to travel, hotspots) and About.
Admin (password in the sidebar): forecast map with all models, model comparison and an admin page.

Usage:
    streamlit run app.py

Reads data/processed/ (from data_preprocessing.py) and results/ (from train.py).
The admin password is read from the DARB_ADMIN_PASSWORD environment variable. If it is not set, admin sign-in is turned off.
"""
import base64
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import folium
import requests
import streamlit as st
from streamlit_folium import st_folium

import plan_ahead

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
HORIZONS = {"Now": 0, "+15 min": 15, "+30 min": 30, "+60 min": 60}
COLOURS = {"Green": "#2ea043", "Yellow": "#e6aa14", "Red": "#d73027", "Blue": "#2f6fdf"}
NAMES = {"naive": "Naive", "historical_average": "Historical average", "linear_regression": "Linear Regression",
         "xgboost": "XGBoost", "lstm": "LSTM", "gru": "GRU"}
ADMIN_PASSWORD = os.environ.get("DARB_ADMIN_PASSWORD", "")
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun/holiday"]
NIGHT = [22, 23, 0, 1, 2, 3, 4, 5]          # few cars at night, so the sensor speeds are not reliable
SENSOR_RADIUS_M = 150                        # a route part "passes a sensor" if a sensor is this close

# well-known places for the trip planner (lat, lon)
PLACES = {
    "Airport T4 (Barajas)": (40.4919, -3.5934),
    "Airport T1/T2 (Barajas)": (40.4683, -3.5706),
    "Atocha station": (40.4065, -3.6896),
    "Chamartín station": (40.4722, -3.6826),
    "Puerta del Sol": (40.4169, -3.7035),
    "Plaza de España": (40.4233, -3.7122),
    "Moncloa": (40.4351, -3.7190),
    "Príncipe Pío": (40.4210, -3.7206),
    "Santiago Bernabéu stadium": (40.4531, -3.6883),
    "Metropolitano stadium": (40.4362, -3.5995),
    "Retiro Park": (40.4153, -3.6844),
    "IFEMA (trade fair)": (40.4636, -3.6163),
    "Cuatro Torres (business area)": (40.4766, -3.6878),
    "Plaza de Castilla": (40.4666, -3.6889),
    "Ciudad Universitaria": (40.4475, -3.7270),
    "La Paz hospital": (40.4810, -3.6870),
    "Las Ventas": (40.4320, -3.6630),
    "Avenida de América": (40.4381, -3.6766),
    "Méndez Álvaro bus station": (40.3951, -3.6788),
    "Madrid Río (Puente de Toledo)": (40.4018, -3.7155),
    "Puente de Vallecas": (40.3980, -3.6690),
    "Casa de Campo": (40.4180, -3.7350),
}

_meta = DATA / "meta.json"
CITY = json.loads(_meta.read_text()).get("city", "Madrid") if _meta.exists() else "Madrid"

ASSETS = ROOT / "assets"
DARB_LOGO, DARB_ICON = ASSETS / "darb_logo.png", ASSETS / "darb_icon.png"
SEU_NEW, SEU_OLD = ASSETS / "seu_logo_new.svg", ASSETS / "seu_logo.png"
SEU_URL = "https://seu.edu.sa/media/1117864/seu_logo_h.svg"

st.set_page_config(page_title="Darb traffic forecast", page_icon=str(DARB_ICON) if DARB_ICON.exists() else "🚦",
                   layout="wide")

# design: navy and light blue, the same colours as the Darb logo
st.markdown("""
<style>
h1, h2, h3 {color: #16324f;}
[data-testid="stMetric"] {background: #f4f7fa; border: 1px solid #dde5ee; border-left: 5px solid #16324f;
                          border-radius: 10px; padding: 10px 14px;}
[data-testid="stSidebar"] {background: #eef3f8;}
.darb-header {background: linear-gradient(90deg, #16324f 0%, #1f4e79 100%); border-radius: 14px;
              padding: 18px 26px; color: white; margin-bottom: 6px;}
.darb-header h1 {color: white; margin: 0; font-size: 2.1rem;}
.darb-header p {color: #d6e4f0; margin: 2px 0 0 0;}
.logo-box {background: white; border-radius: 12px; padding: 8px; text-align: center;}
.logo-box img {max-width: 100%; max-height: 90px;}
.route-box {background: #f4f7fa; border: 1px solid #dde5ee; border-radius: 10px; padding: 12px 16px;}
.stTabs [data-baseweb="tab"] {font-size: 1.05rem; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def seu_logo():
    """University logo: the new one from seu.edu.sa (downloaded once), or the old one if there is no internet."""
    if not SEU_NEW.exists():
        try:
            r = requests.get(SEU_URL, timeout=8)
            if r.ok and b"<svg" in r.content[:2000]:
                SEU_NEW.write_bytes(r.content)
        except requests.RequestException:
            pass
    if SEU_NEW.exists():
        return "data:image/svg+xml;base64," + base64.b64encode(SEU_NEW.read_bytes()).decode()
    if SEU_OLD.exists():
        return "data:image/png;base64," + base64.b64encode(SEU_OLD.read_bytes()).decode()
    return None


def logo_html(src):
    return f'<div class="logo-box"><img src="{src}"></div>' if src else ""


if DARB_LOGO.exists():
    st.logo(str(DARB_LOGO), icon_image=str(DARB_ICON), size="large")


@st.cache_data
def load():
    sensors = pd.read_csv(DATA / "sensors.csv")
    sensors["id"] = sensors["id"].astype(str)
    speed = pd.read_parquet(DATA / "speed.parquet")
    scores = pd.read_csv(RESULTS / "model_scores.csv")
    best_first = scores[scores["horizon"] == "60 min"].sort_values("MAE")["model"].tolist()
    forecasts = {}
    for key, name in sorted(NAMES.items(), key=lambda kv: best_first.index(kv[1]) if kv[1] in best_first else 99):
        file = RESULTS / f"{key}_test_forecasts.parquet"
        if file.exists() and key not in ("naive", "historical_average"):
            fc = pd.read_parquet(file)
            fc["sensor_id"] = fc["sensor_id"].astype(str)
            forecasts[name + (" (best)" if not forecasts else "")] = fc
    return sensors, speed, forecasts, scores


def status(speed_kmh, free_flow):
    ratio = speed_kmh / free_flow
    return np.select([ratio >= 0.75, ratio >= 0.50], ["Green", "Yellow"], "Red")


@st.cache_resource
def load_plan(ids):
    """Calendar model + usual speeds for the Overview map (None if train.py has not made them yet)."""
    model_file, table_file = ROOT / "saved_models" / "calendar.json", RESULTS / "usual_speed.parquet"
    if not (model_file.exists() and table_file.exists()):
        return None, None
    import xgboost as xgb
    model = xgb.XGBRegressor()
    model.load_model(model_file)
    table = pd.read_parquet(table_file).set_index(["day_type", "hour", "minute"])
    table.columns = table.columns.astype(str)
    return model, table[list(ids)]


def sector(lat, lon):
    """Compass sector of each sensor around the centre of the sensor network (N, NE, E, ...)."""
    angle = np.degrees(np.arctan2(lat - lat.mean(), (lon - lon.mean()) * np.cos(np.radians(lat.mean()))))
    names = np.array(["E", "NE", "N", "NW", "W", "SW", "S", "SE"])
    return names[((angle + 22.5) % 360 // 45).astype(int)]


def distance_m(lat1, lon1, lat2, lon2):
    """Distance in metres between points (haversine). Works on numpy arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371000 * 2 * np.arcsin(np.sqrt(a))


@st.cache_data(show_spinner="Finding the route...")
def get_route(start, end):
    """Driving route from the free OSRM service (OpenStreetMap). Returns (points as [lat, lon], seconds) or None."""
    url = (f"https://router.project-osrm.org/route/v1/driving/"
           f"{start[1]},{start[0]};{end[1]},{end[0]}?overview=full&geometries=geojson")
    try:
        r = requests.get(url, timeout=15)
        route = r.json()["routes"][0]
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None
    points = [[lat, lon] for lon, lat in route["geometry"]["coordinates"]]
    return points, route["duration"]


def colour_route(points, snap):
    """Split the route into small parts and colour each one by the nearest sensor (blue if no sensor is close).

    Returns a table with one row per part: start, end, length (m), colour, sensor id, sensor name, speed.
    """
    pts = np.array(points)
    a, b = pts[:-1], pts[1:]
    mid_lat, mid_lon = (a[:, 0] + b[:, 0]) / 2, (a[:, 1] + b[:, 1]) / 2
    # distance from every part's middle point to every sensor (parts x sensors)
    d = distance_m(mid_lat[:, None], mid_lon[:, None], snap["lat"].values[None, :], snap["lon"].values[None, :])
    nearest = d.argmin(axis=1)
    near = d[np.arange(len(d)), nearest] <= SENSOR_RADIUS_M
    parts = pd.DataFrame({
        "start": list(map(tuple, a)), "end": list(map(tuple, b)),
        "length_m": distance_m(a[:, 0], a[:, 1], b[:, 0], b[:, 1]),
        "colour": np.where(near, snap["status"].values[nearest], "Blue"),
        "sensor": np.where(near, snap["id"].values[nearest], ""),
        "name": np.where(near, snap["area"].values[nearest], ""),
        "speed": np.where(near, snap["speed"].values[nearest], np.nan),
    })
    return parts


def route_runs(parts):
    """Join neighbour parts with the same colour into one line (fewer lines to draw, and easy to count slow parts)."""
    run_id = (parts["colour"] != parts["colour"].shift()).cumsum()
    runs = []
    for _, g in parts.groupby(run_id, sort=False):
        runs.append({"colour": g["colour"].iloc[0], "points": [g["start"].iloc[0]] + list(g["end"]),
                     "length_m": g["length_m"].sum(), "names": [n for n in g["name"].unique() if n],
                     "min_speed": g["speed"].min()})
    return runs


def nearest_place(lat, lon):
    """Name of the closest well-known place, so users get "near Atocha station" instead of a sensor code."""
    names = list(PLACES)
    coords = np.array(list(PLACES.values()))
    return names[int(distance_m(lat, lon, coords[:, 0], coords[:, 1]).argmin())]


sensors, speed, forecasts, scores = load()
sensors["sector"] = sector(sensors["lat"], sensors["lon"])
sensors["area"] = [nearest_place(la, lo) for la, lo in zip(sensors["lat"], sensors["lon"])]
cal_model, usual = load_plan(tuple(sensors["id"]))


def plan_speeds(times):
    """Expected speed (time x sensor) from the calendar model, for any future times."""
    X = plan_ahead.features(times, usual, sensors["free_flow_speed"].values)
    return pd.DataFrame(cal_model.predict(X.reshape(-1, X.shape[-1])).reshape(len(times), -1),
                        index=pd.DatetimeIndex(times), columns=sensors["id"].values)


# ---------------- sidebar: admin login ----------------
if "admin" not in st.session_state:
    st.session_state.admin = False

with st.sidebar:
    if st.session_state.admin:
        st.success("Signed in as admin")
        if st.button("Sign out", width="stretch"):
            st.session_state.admin = False
            st.rerun()
    else:
        with st.expander("Admin sign in"):
            with st.form("login", border=False):
                pw = st.text_input("Password", type="password")
                if st.form_submit_button("Sign in", width="stretch"):
                    if ADMIN_PASSWORD and pw == ADMIN_PASSWORD:
                        st.session_state.admin = True
                        st.rerun()
                    else:
                        st.error("Wrong password")
admin = st.session_state.admin

# ---------------- header ----------------
h1, h2, h3 = st.columns([1.3, 4, 1.3], vertical_alignment="center")
if DARB_LOGO.exists():
    h1.markdown(logo_html("data:image/png;base64," + base64.b64encode(DARB_LOGO.read_bytes()).decode()),
                unsafe_allow_html=True)
h2.markdown(f'<div class="darb-header"><h1>Traffic forecast map</h1>'
            f'<p>{CITY} M-30 road sensors · {"admin view" if admin else "expected traffic for any day and time"}</p></div>',
            unsafe_allow_html=True)
h3.markdown(logo_html(seu_logo()), unsafe_allow_html=True)

# ---------------- sidebar: controls (admin only) ----------------
fc = None
if admin:
    with st.sidebar:
        st.header("Controls")
        model_name = st.radio("Model", list(forecasts))
        fc = forecasts[model_name]
        times = sorted(fc["issued_at"].unique())
        stamps = pd.DatetimeIndex(times)
        rush = [t for t in stamps if t.hour == 8 and t.minute == 0 and t.weekday() < 5]
        start = rush[0] if rush else stamps[len(stamps) // 2]
        pick_day = st.date_input("Date (test days)", value=start.date(), min_value=stamps.min().date(),
                                 max_value=stamps.max().date())
        slots = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]
        pick_time = st.selectbox("Time", slots, index=slots.index(start.strftime("%H:%M")))
        now = pd.Timestamp(f"{pick_day} {pick_time}")
        if now not in set(stamps):
            now = stamps[stamps.get_indexer([now], method="nearest")[0]]
            st.caption(f"No forecast at that exact time; showing {now:%d %b %H:%M}.")
        horizon = st.select_slider("Show traffic at", options=list(HORIZONS), value="+30 min")
        show_actual = st.toggle("Show what really happened instead", value=False,
                                help="Compare the forecast with the real speeds at that time.")

with st.sidebar:
    st.divider()
    st.caption("Senior Project · Data Science  \nSaudi Electronic University")

if admin:
    tab_plan, tab_map, tab_models, tab_admin, tab_about = st.tabs(
        ["Overview map", "Forecast map", "Model comparison", "Admin", "About"])
else:
    tab_plan, tab_about = st.tabs(["Overview map", "About"])
    tab_map = tab_models = tab_admin = None

# ---------------- Forecast map (admin) ----------------
if tab_map is not None:
    mins = HORIZONS[horizon]
    target_time = pd.Timestamp(now) + pd.Timedelta(minutes=mins)
    snap = sensors.set_index("id")[["name", "lat", "lon", "free_flow_speed"]].copy()
    if mins == 0 or show_actual:
        snap["speed"] = speed.loc[target_time].reindex(snap.index).values if target_time in speed.index else np.nan
        source = "measured"
    else:
        rows = fc[fc["issued_at"] == now.to_datetime64()].set_index("sensor_id")
        snap["speed"] = rows[f"pred_{mins}min"].reindex(snap.index).values
        source = "forecast"
    snap = snap.dropna(subset=["speed"]).reset_index().rename(columns={"index": "id"})
    snap["status"] = status(snap["speed"], snap["free_flow_speed"])
    snap["speed_txt"] = snap["speed"].round(0).astype(int).astype(str)

    with tab_map:
        st.subheader(f"{target_time:%A %d %B, %H:%M} · {source} speeds" + (f" ({model_name.replace(' (best)', '')})" if source == "forecast" else ""))
        counts = snap["status"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🟢 Free flowing", int(counts.get("Green", 0)))
        c2.metric("🟡 Slow", int(counts.get("Yellow", 0)))
        c3.metric("🔴 Congested", int(counts.get("Red", 0)))
        c4.metric("Average speed", f"{snap['speed'].mean():.0f} km/h")

        m = folium.Map(location=[snap["lat"].mean(), snap["lon"].mean()], zoom_start=12, tiles="OpenStreetMap",
                       control_scale=True)
        for r in snap.itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=6, color="white", weight=1, fill=True,
                                fill_color=COLOURS[r.status], fill_opacity=0.95,
                                tooltip=f"{r.name}<br><b>{r.speed_txt} km/h</b> · {r.status}").add_to(m)
        st_folium(m, height=560, use_container_width=True, returned_objects=[], key="map")

        st.subheader("Sensor detail")
        names = snap.sort_values("name")[["id", "name"]]
        default = names.index[names["name"].str.contains("M-30", case=False)].min()
        pick = st.selectbox("Sensor", names["id"], format_func=lambda i: f"{i} · {names.set_index('id').loc[i, 'name']}",
                            index=int(names.index.get_loc(default)) if pd.notna(default) else 0)
        day = pd.Timestamp(now).normalize()
        actual = speed.loc[day:day + pd.Timedelta(days=1), pick].rename("actual speed")
        one = fc[fc["sensor_id"] == pick].set_index("issued_at")
        k = mins or 30
        pred = one[f"pred_{k}min"].copy()
        pred.index = pred.index + pd.Timedelta(minutes=k)
        pred = pred.loc[day:day + pd.Timedelta(days=1)].rename(f"forecast made {k} min earlier")
        st.line_chart(pd.concat([actual, pred], axis=1), y_label="km/h")

# ---------------- Overview map (everyone) ----------------
with tab_plan:
    if cal_model is None:
        st.info("Run train.py (with the calendar model) to enable the overview map.")
    else:
        days = scores[scores["horizon"] == "days ahead"].set_index("model")["MAE"]
        st.caption("Expected traffic for any date and time, from the calendar (day, time, holidays, month). "
                   "It knows the usual patterns but not accidents, roadworks or weather."
                   + (f" Average error on the test days: {days['Calendar XGBoost']:.1f} km/h." if "Calendar XGBoost" in days else ""))

        p1, p2, p3, p4 = st.columns(4)
        when_day = p1.date_input("Date", value=pd.Timestamp.now().normalize() + pd.Timedelta(days=2), key="plan_day")
        plan_slots = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]
        when_time = p2.selectbox("Time", plan_slots, index=plan_slots.index("08:00"), key="plan_time")
        place_from = p3.selectbox("From", list(PLACES), index=None, placeholder="Choose a place")
        place_to = p4.selectbox("To", list(PLACES), index=None, placeholder="Choose a place")
        when = pd.Timestamp(f"{when_day} {when_time}")
        if plan_ahead.holiday_flags([when])[0]:
            st.write("This date is a public holiday in Madrid, so traffic is expected to look like a Sunday.")

        whole_day = plan_speeds(pd.date_range(when.normalize(), periods=96, freq="15min"))
        plan_snap = sensors.copy()
        plan_snap["speed"] = whole_day.loc[when].values
        plan_snap["status"] = status(plan_snap["speed"], plan_snap["free_flow_speed"])

        # trip planner: route between the two places, coloured by the sensors it passes
        route, parts = None, None
        if place_from and place_to:
            if place_from == place_to:
                st.warning("From and To are the same place.")
            else:
                route = get_route(PLACES[place_from], PLACES[place_to])
                if route is None:
                    st.warning("Could not reach the route service (it needs internet). Showing the map without a route.")
                else:
                    parts = colour_route(route[0], plan_snap)

        st.subheader(f"Expected traffic · {when:%A %d %B %Y, %H:%M}")
        counts = plan_snap["status"].value_counts()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("🟢 Free flowing", int(counts.get("Green", 0)))
        k2.metric("🟡 Slow", int(counts.get("Yellow", 0)))
        k3.metric("🔴 Congested", int(counts.get("Red", 0)))
        k4.metric("Average speed", f"{plan_snap['speed'].mean():.0f} km/h")

        pm = folium.Map(location=[plan_snap["lat"].mean(), plan_snap["lon"].mean()], zoom_start=12, tiles="OpenStreetMap",
                        control_scale=True)
        for r in plan_snap.itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=5 if parts is not None else 6, color="white", weight=1, fill=True,
                                fill_color=COLOURS[r.status], fill_opacity=0.9,
                                tooltip=f"Near {r.area}<br><b>{r.speed:.0f} km/h</b> · {r.status}").add_to(pm)
        if parts is not None:
            runs = route_runs(parts)
            for run in runs:
                tip = ("No sensor on this part" if run["colour"] == "Blue"
                       else f"near {run['names'][0]}<br>expected {run['min_speed']:.0f} km/h · {run['colour']}")
                folium.PolyLine(run["points"], color=COLOURS[run["colour"]], weight=7, opacity=0.9, tooltip=tip).add_to(pm)
            folium.Marker(PLACES[place_from], tooltip=f"From: {place_from}", icon=folium.Icon(color="darkblue", icon="play")).add_to(pm)
            folium.Marker(PLACES[place_to], tooltip=f"To: {place_to}", icon=folium.Icon(color="darkblue", icon="flag")).add_to(pm)
            pm.fit_bounds([[min(p[0] for p in route[0]), min(p[1] for p in route[0])],
                           [max(p[0] for p in route[0]), max(p[1] for p in route[0])]])
        st_folium(pm, height=560, use_container_width=True, returned_objects=[], key="plan_map")

        if parts is not None:
            total_km = parts["length_m"].sum() / 1000
            covered = 100 * parts.loc[parts["colour"] != "Blue", "length_m"].sum() / parts["length_m"].sum()
            slow = [r for r in runs if r["colour"] in ("Yellow", "Red")]
            text = (f"<b>Route: {total_km:.1f} km</b> · {covered:.0f}% passes our sensors · "
                    f"{len(slow)} slow part{'s' if len(slow) != 1 else ''} · normal drive time about {route[1] / 60:.0f} min")
            if slow:
                # one line per area: the slowest expected speed there
                areas = {}
                for r in slow:
                    a = r["names"][0]
                    if a not in areas or r["min_speed"] < areas[a][1]:
                        areas[a] = (r["colour"], r["min_speed"])
                text += "<br>Slow parts: " + "; ".join(
                    f"{'🔴' if c == 'Red' else '🟡'} near {a} ({v:.0f} km/h)" for a, (c, v) in areas.items())
            st.markdown(f'<div class="route-box">{text}<br><span style="color:#5a6b7d;font-size:0.9em;">'
                        f'Green / yellow / red = expected speed on roads with a sensor. Blue = no sensor on that road.</span></div>',
                        unsafe_allow_html=True)

        # best time to travel: expected average speed over the day (on the route if there is one)
        on_route = sorted(set(parts["sensor"]) - {""}) if parts is not None else []
        ok = sensors["free_flow_speed"].values > 10                  # skip sensors with broken speed readings
        cols = on_route if on_route else sensors["id"].values[ok]
        st.subheader("Best time to travel" + (" on this route" if on_route else " in the city"))
        avg = whole_day[cols].mean(axis=1).between_time("07:00", "23:45")
        best, worst = avg.idxmax(), avg.idxmin()
        st.markdown(f"🟢 Best time to travel: **{best:%H:%M}** (about {avg.max():.0f} km/h) · "
                    f"🔴 Avoid: **{worst:%H:%M}** (about {avg.min():.0f} km/h)")
        chart = pd.DataFrame({"time": avg.index.strftime("%H:%M"), "speed (km/h)": avg.round(1).values})
        import altair as alt
        bars = alt.Chart(chart).mark_bar(clip=True, color="#16324f").encode(
            x=alt.X("time:N", title="Time", sort=None, axis=alt.Axis(values=list(chart["time"][::4]))),
            y=alt.Y("speed (km/h):Q", title="Expected average speed (km/h)", scale=alt.Scale(domain=[float(np.floor(avg.min() - 5)), float(np.ceil(avg.max() + 2))], clamp=True)),
            tooltip=["time", "speed (km/h)"])
        st.altair_chart(bars, width="stretch")

        # hotspots: share of roads congested by day and hour, all 24 hours
        st.subheader("Congestion hotspots")
        ur = usual.loc[:, ok] / sensors["free_flow_speed"].values[ok]
        heat = (ur < 0.5).mean(axis=1).mul(100).groupby(level=["day_type", "hour"]).mean().unstack("hour")
        heat.index = [DAY_NAMES[d] for d in heat.index]
        heat = heat.astype(float)
        heat[[h for h in NIGHT if h in heat.columns]] = np.nan
        ex_day, ex_hour = heat.stack().idxmax()
        heat.columns = [f"{h:02d}:00" for h in heat.columns]
        st.write("**Share of roads congested (%)**, on a usual day")
        st.caption(f"Example: {heat.loc[ex_day, f'{ex_hour:02d}:00']:.0f} under {ex_day} {ex_hour:02d}:00 means about "
                   f"{heat.loc[ex_day, f'{ex_hour:02d}:00']:.0f}% of the roads are usually congested on {ex_day} at "
                   f"{ex_hour:02d}:00. A road counts as congested below 50% of its normal speed. "
                   "– = few cars at night, no reliable reading.")
        shown = heat.map(lambda v: "–" if pd.isna(v) else f"{v:.0f}")      # night boxes show "–"
        night_cols = [f"{h:02d}:00" for h in NIGHT if f"{h:02d}:00" in shown.columns]
        st.dataframe(shown.style.background_gradient(cmap="Reds", axis=None, gmap=heat.fillna(0))
                     .set_properties(subset=night_cols, **{"background-color": "#eef1f5", "color": "#8a96a3"}),
                     width="stretch")

        # the 10 roads that are congested most often
        red_share = (ur < 0.5).loc[~ur.index.get_level_values("hour").isin(NIGHT)].mean()
        day_ur = ur.loc[~ur.index.get_level_values("hour").isin(NIGHT)]
        worst_slot = day_ur.idxmin()
        top = sensors[ok].assign(**{"congested (% of daytime)": 100 * red_share.values,
                                    "worst time": [f"{DAY_NAMES[d]} {h:02d}:{mi:02d}" for d, h, mi in worst_slot.values],
                                    "lowest usual speed (km/h)": (day_ur.min() * sensors["free_flow_speed"].values[ok]).round(0).values})
        top = top.sort_values("congested (% of daytime)", ascending=False).head(10)
        st.write("**Where the jams usually are**: the 10 places that are congested most often (bigger dot = more often)")
        hm = folium.Map(location=[sensors["lat"].mean(), sensors["lon"].mean()], zoom_start=12, tiles="OpenStreetMap",
                        control_scale=True)
        biggest = top["congested (% of daytime)"].max()
        for _, r in top.iterrows():
            share = r["congested (% of daytime)"]
            folium.CircleMarker([r["lat"], r["lon"]], radius=8 + 14 * share / biggest, color="white", weight=2, fill=True,
                                fill_color=COLOURS["Red"], fill_opacity=0.8,
                                tooltip=f"<b>Near {r['area']}</b><br>congested {share:.0f}% of the daytime<br>"
                                        f"usually worst: {r['worst time']}<br>"
                                        f"lowest speed: {r['lowest usual speed (km/h)']:.0f} km/h").add_to(hm)
        st_folium(hm, height=460, use_container_width=True, returned_objects=[], key="hot_map")
        if admin:
            st.write("Sensor table (admin)")
            st.dataframe(top[["id", "name", "area", "sector", "congested (% of daytime)", "worst time", "lowest usual speed (km/h)"]]
                         .style.format({"congested (% of daytime)": "{:.0f}"}), width="stretch", hide_index=True)

# ---------------- Model comparison (admin) ----------------
if tab_models is not None:
    with tab_models:
        st.subheader("Average error on the test days (km/h, lower is better)")
        order = [m for m in ["Naive", "Historical average", "Linear Regression", "XGBoost", "LSTM", "GRU"] if m in set(scores["model"])]
        mae = scores.pivot(index="model", columns="horizon", values="MAE").reindex(order)[["15 min", "30 min", "60 min"]]
        st.dataframe(mae.style.format("{:.2f}").highlight_min(axis=0, color="#c8e6c9"), width="stretch")
        st.bar_chart(mae.T, stack=False, y_label="MAE km/h")
        acc = scores.pivot(index="model", columns="horizon", values="Colour acc %").reindex(order)[["15 min", "30 min", "60 min"]]
        st.subheader("Green / Yellow / Red predicted correctly (%)")
        st.dataframe(acc.style.format("{:.1f}"), width="stretch")

# ---------------- Admin page ----------------
if tab_admin is not None:
    with tab_admin:
        st.subheader("Data")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Sensors", len(sensors))
        a2.metric("Time steps (15 min)", f"{len(speed):,}")
        a3.metric("First reading", f"{speed.index.min():%d %b %Y}")
        a4.metric("Last reading", f"{speed.index.max():%d %b %Y}")
        st.caption(f"Missing speed values after cleaning: {100 * speed.isna().mean().mean():.2f}%")

        st.subheader("Saved files")
        files = [f for folder in ("saved_models", "results", "data/processed") for f in sorted((ROOT / folder).glob("*"))
                 if f.is_file()]
        st.dataframe(pd.DataFrame({"file": [str(f.relative_to(ROOT)) for f in files],
                                   "size (MB)": [round(f.stat().st_size / 1e6, 2) for f in files]}),
                     width="stretch", hide_index=True)

        st.subheader("All scores (model_scores.csv)")
        st.dataframe(scores, width="stretch", hide_index=True)

# ---------------- About ----------------
with tab_about:
    st.markdown("""
**Darb** shows the expected traffic on Madrid's M-30 roads for any day and time, and helps you plan a trip.

- **Overview map**: pick a date and time to see the expected traffic. Pick **From** and **To** to see your route:
  green, yellow or red where the road has one of our sensors, blue where it has none.
- **Best time to travel**: the expected average speed over the day, with the best time and the time to avoid.
- **Congestion hotspots**: when and where the roads are usually congested.

Colours:
- 🟢 **Green**: at least 75% of the road's normal free-flow speed
- 🟡 **Yellow**: 50–75%
- 🔴 **Red**: below 50%

Data: """ + ("Madrid City Council open traffic data (datos.madrid.es)" if CITY == "Madrid" else f"{CITY} traffic sensors") + """, 15-minute readings.
Routes: OpenStreetMap (OSRM route service).
""")
