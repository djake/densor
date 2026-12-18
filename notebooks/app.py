"""Densor explorer: a Streamlit app for browsing the readings and querying them with SQL.

Start it with `notebooks/app` (or `uv run streamlit run app.py` in notebooks/). Data comes from the same
loader as the notebooks (`densor_data`), so the local copy of the bucket, the live tail and every environment
variable (DENSOR_OFFLINE, DENSOR_LIVE, TEMP_UNIT, ...) work the same way here.

Pages:
- Time series: pick sites, sensors (by name or description), a date range and metrics; plots them on one time axis.
- Sensors: one row per sensor with when it last reported, battery, link quality and latest values.
- SQL: run any DuckDB query against the loaded tables and chart the result.
"""
import time
from datetime import timedelta

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import densor_data as dd

LOCAL_TZ = dd.LOCAL_TZ
TEMP_UNIT = dd.TEMP_UNIT

# column -> (label, unit)
METRICS = {
    "temp": (f"Temperature (°{TEMP_UNIT})", f"°{TEMP_UNIT}"),
    "humidity": ("Relative humidity (%)", "%"),
    "pressure": ("Air pressure (hPa)", "hPa"),
    "battery": ("Battery (%)", "%"),
    "voltage": ("Battery voltage (mV)", "mV"),
    "linkquality": ("Link quality", "LQI"),
}
BUCKETS = {"raw": None, "1 min": "1 minute", "5 min": "5 minutes", "15 min": "15 minutes",
           "1 hour": "1 hour", "6 hours": "6 hours", "1 day": "1 day"}
MAX_POINTS_PER_SENSOR = 2000  # "auto" picks the smallest bucket that keeps each line under this
HEARTBEAT = timedelta(hours=1)  # sensors report on change plus an hourly heartbeat
TABLES_HELP = f"""
**`readings`**: one row per reading, unnamed and ignored devices dropped. Columns: `site`, `ieee`, `name`,
`description`, `ts` (TIMESTAMPTZ; this connection's time zone is {LOCAL_TZ}, so it shows local time and
`date_trunc('day', ts)` gives local days), `temperature` (°C), `temp` (°{TEMP_UNIT}), `humidity`, `pressure`,
`battery`, `voltage`, `linkquality`.

**`sensors`**: one row per sensor: `site`, `name`, `description`, `ieee`, `first_seen`, `last_seen`, `readings`.

**`readings_raw`**: what the loader read before any cleaning (`ts_utc` is a string, unnamed devices included).

DuckDB SQL reference: https://duckdb.org/docs/sql/introduction
"""
EXAMPLES = {
    "Latest reading per sensor": """
SELECT site, name, description, arg_max(temp, ts) AS temp, arg_max(humidity, ts) AS humidity, max(ts) AS last_seen
FROM readings
GROUP BY ALL
ORDER BY site, description""",
    "Hourly mean temperature per site": """
SELECT site, time_bucket(INTERVAL 1 hour, ts) AS hour, avg(temp) AS temp, count(DISTINCT name) AS sensors
FROM readings
GROUP BY ALL
ORDER BY hour""",
    "Daily range per sensor (last 14 days)": """
SELECT date_trunc('day', ts) AS day, site, description, min(temp) AS lo, max(temp) AS hi, max(temp) - min(temp) AS swing
FROM readings
WHERE ts > now() - INTERVAL 14 days
GROUP BY ALL
ORDER BY day, swing DESC""",
    "Readings per sensor per day": """
SELECT date_trunc('day', ts) AS day, site, name, count(*) AS n
FROM readings
GROUP BY ALL
ORDER BY day""",
}

st.set_page_config(page_title="Densor explorer", layout="wide")


# ---------------------------------------------------------------- data

@st.cache_resource(show_spinner="Loading readings…")
def load():
    """The DuckDB connection with `readings`, `sensors` and `readings_raw`, and when it was loaded.

    Cached for the life of the server (shared by every browser tab) until "Reload data" clears it.
    """
    con, roots = dd.connect()
    df = dd.load_readings(con, roots)
    con.execute("ALTER TABLE readings RENAME TO readings_raw")
    con.execute(f"SET TimeZone = '{LOCAL_TZ}'")
    con.register("df", df.drop(columns=["ts_utc", "ts_local"]))
    con.execute("CREATE TABLE readings AS SELECT * FROM df ORDER BY ts")
    con.unregister("df")
    con.execute("""
        CREATE TABLE sensors AS
        SELECT site, name, max(description) AS description, any_value(ieee) AS ieee,
               min(ts) AS first_seen, max(ts) AS last_seen, count(*) AS readings
        FROM readings GROUP BY site, name ORDER BY site, description""")
    return con, dd.timings(), pd.Timestamp.now(tz=LOCAL_TZ)


def query(sql, params=None):
    """Run a query on its own cursor (Streamlit runs each session in its own thread) and return a DataFrame."""
    con, _, _ = load()
    with con.cursor() as cur:
        return cur.execute(sql, params or []).df()


def sidebar_status():
    con, timings, loaded_at = load()
    with st.sidebar:
        newest = query("SELECT site, max(ts) AS newest FROM readings GROUP BY site ORDER BY site")
        st.caption(f"Loaded {loaded_at:%b %-d %H:%M}. Newest reading: "
                   + ", ".join(f"{r.site} {r.newest:%b %-d %H:%M}" for r in newest.itertuples()))
        if st.button("Reload data", help="Sync the local copy with the bucket (and the live tail) and reload"):
            load.clear()
            st.rerun()
        with st.expander("Load timings"):
            st.dataframe(timings, hide_index=True)


def sensor_label(row, by):
    if by == "description" and row["description"]:
        return f"{row['site']}: {row['description']}"
    return row["name"]


# ---------------------------------------------------------------- time series

def auto_bucket(start, end):
    span = end - start
    for label, interval in BUCKETS.items():
        if interval is None:
            # Raw is fine when the sensors' typical rate (roughly one reading per few minutes) keeps lines short.
            if span <= timedelta(days=2):
                return label
            continue
        if span / pd.Timedelta(interval) <= MAX_POINTS_PER_SENSOR:
            return label
    return "1 day"


def break_gaps(df, by, gap):
    """Insert an empty row wherever a sensor went quiet for longer than `gap`, so the line breaks instead of
    drawing a straight segment across missing data."""
    df = df.sort_values([by, "ts"])
    quiet = df.groupby(by)["ts"].diff() > gap
    if not quiet.any():
        return df
    gaps = df.loc[quiet, [by, "ts"]].copy()
    gaps["ts"] = gaps["ts"] - pd.Timedelta(seconds=1)
    return pd.concat([df, gaps]).sort_values([by, "ts"])


def page_timeseries():
    sensors = query("SELECT * FROM sensors")
    first = sensors["first_seen"].min().date()
    last = sensors["last_seen"].max().date()

    with st.sidebar:
        st.subheader("Filters")
        sites = st.multiselect("Sites", sorted(sensors["site"].unique()), default=sorted(sensors["site"].unique()))
        label_by = st.radio("Label sensors by", ["description", "name"], horizontal=True)
        sensors["label"] = sensors.apply(sensor_label, axis=1, by=label_by)
        text = st.text_input("Sensor contains", placeholder="e.g. closet, basement, 02b",
                             help="Matches name or description, case-insensitive")
        pool = sensors[sensors["site"].isin(sites)]
        if text:
            match = (pool["name"].str.contains(text, case=False, regex=False)
                     | pool["description"].str.contains(text, case=False, regex=False))
            pool = pool[match]
        picked = st.multiselect("Sensors (empty = all matching)", pool["label"].tolist())
        chosen = pool[pool["label"].isin(picked)] if picked else pool
        default_start = max(first, last - timedelta(days=7))
        dates = st.date_input("Dates (local)", (default_start, last), min_value=first, max_value=last)
        metrics = st.multiselect("Metrics", list(METRICS), default=["temp", "humidity"],
                                 format_func=lambda m: METRICS[m][0])
        bucket = st.selectbox("Resolution", ["auto", *BUCKETS], help="Readings are averaged within each bucket")
        agg = st.selectbox("Aggregate", ["avg", "min", "max", "median"], disabled=bucket == "raw")

    if not (len(dates) == 2 and metrics and len(chosen)):
        st.info("Pick at least one site, sensor, metric and a start and end date.")
        return
    start = pd.Timestamp(dates[0], tz=LOCAL_TZ)
    end = pd.Timestamp(dates[1], tz=LOCAL_TZ) + pd.Timedelta(days=1)
    if bucket == "auto":
        bucket = auto_bucket(start, end)
    interval = BUCKETS[bucket]

    cols = ", ".join(metrics)
    if interval is None:
        sql = f"""SELECT site, name, ts, {cols} FROM readings
                  WHERE list_contains(?, name) AND ts >= ? AND ts < ? ORDER BY ts"""
        params = [chosen["name"].tolist(), start, end]
    else:
        aggs = ", ".join(f"{agg}({m}) AS {m}" for m in metrics)
        sql = f"""SELECT site, name, time_bucket(?::INTERVAL, ts, '{LOCAL_TZ}') AS ts, {aggs}, count(*) AS n
                  FROM readings WHERE list_contains(?, name) AND ts >= ? AND ts < ?
                  GROUP BY ALL ORDER BY ts"""
        params = [interval, chosen["name"].tolist(), start, end]
    t0 = time.perf_counter()
    data = query(sql, params).merge(chosen[["name", "label", "description"]], on="name")
    took = time.perf_counter() - t0
    if data.empty:
        st.warning("No readings match these filters.")
        return
    data["ts"] = data["ts"].dt.tz_convert(LOCAL_TZ)

    st.caption(f"{len(chosen)} sensors · {len(data):,} points at {bucket} resolution"
               f"{'' if interval is None else f' ({agg})'} · query {took * 1000:.0f} ms")
    gap = max(2 * HEARTBEAT, 2 * pd.Timedelta(interval)) if interval else 2 * HEARTBEAT
    plot = break_gaps(data, "label", gap)

    fig = make_subplots(rows=len(metrics), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=[METRICS[m][0] for m in metrics])
    labels = sorted(plot["label"].unique())
    palette = px.colors.qualitative.Dark24 + px.colors.qualitative.Light24
    for i, label in enumerate(labels):
        s = plot[plot["label"] == label]
        for row, m in enumerate(metrics, start=1):
            if s[m].notna().sum() == 0:
                continue
            fig.add_trace(go.Scattergl(
                x=s["ts"], y=s[m], name=label, legendgroup=label, showlegend=row == 1,
                mode="lines", line=dict(width=1.3, color=palette[i % len(palette)], shape="hv" if interval is None else "linear"),
                connectgaps=False, hovertemplate=f"{label}<br>%{{x|%b %-d %H:%M}}<br>%{{y:.2f}} {METRICS[m][1]}<extra></extra>"),
                row=row, col=1)
            fig.update_yaxes(title_text=METRICS[m][1], row=row, col=1)
    fig.update_layout(height=max(420, 330 * len(metrics)), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(font=dict(size=10), itemsizing="constant"), hovermode="closest")
    st.plotly_chart(fig, width="stretch")

    with st.expander("Data"):
        st.dataframe(data.drop(columns=["label"]), hide_index=True)
        st.download_button("Download CSV", data.to_csv(index=False), "densor.csv", "text/csv")
    with st.expander("SQL for this view"):
        st.code(sql.strip() + f"\n-- parameters: {params}", language="sql")


# ---------------------------------------------------------------- sensors

def page_sensors():
    st.subheader("Sensors")
    now = pd.Timestamp.now(tz=LOCAL_TZ)
    df = query("""
        SELECT s.site, s.description, s.name, s.last_seen,
               arg_max(r.temp, r.ts) AS temp, arg_max(r.humidity, r.ts) AS humidity,
               arg_max(r.battery, r.ts) FILTER (WHERE r.battery IS NOT NULL) AS battery,
               arg_max(r.voltage, r.ts) FILTER (WHERE r.voltage IS NOT NULL) AS voltage,
               avg(r.linkquality) FILTER (WHERE r.ts > s.last_seen - INTERVAL 1 day) AS lqi_24h,
               count(*) FILTER (WHERE r.ts > s.last_seen - INTERVAL 1 day) AS readings_24h,
               s.first_seen, s.readings, s.ieee
        FROM sensors s JOIN readings r USING (site, name)
        GROUP BY ALL ORDER BY s.site, s.description""")
    df["quiet_h"] = ((now - df["last_seen"].dt.tz_convert(LOCAL_TZ)).dt.total_seconds() / 3600).round(1)
    sites = st.multiselect("Sites", sorted(df["site"].unique()), default=sorted(df["site"].unique()))
    df = df[df["site"].isin(sites)]
    newest = df.groupby("site")["last_seen"].transform("max")
    # Quiet relative to its own site's newest reading, so an upload that lags (no live tail) doesn't flag everything.
    df["behind_site_h"] = ((newest - df["last_seen"]).dt.total_seconds() / 3600).round(1)
    stale = df["behind_site_h"] > 2 * HEARTBEAT.total_seconds() / 3600
    c1, c2, c3 = st.columns(3)
    c1.metric("Sensors", len(df))
    c2.metric("Quiet > 2 h before their site's newest reading", int(stale.sum()))
    c3.metric("Battery under 20 %", int((df["battery"] < 20).sum()))
    cols = ["site", "description", "name", "last_seen", "quiet_h", "behind_site_h", "temp", "humidity", "battery",
            "voltage", "lqi_24h", "readings_24h", "first_seen", "readings", "ieee"]
    st.dataframe(
        df[cols].style.apply(lambda r: ["background-color: rgba(255, 80, 80, .18)"] * len(r)
                             if r["behind_site_h"] > 2 else [""] * len(r), axis=1),
        hide_index=True, width="stretch", height=min(38 * (len(df) + 1), 1200),
        column_config={
            "last_seen": st.column_config.DatetimeColumn("last seen", format="MMM D HH:mm", timezone=LOCAL_TZ),
            "first_seen": st.column_config.DatetimeColumn("first seen", format="MMM D", timezone=LOCAL_TZ),
            "quiet_h": st.column_config.NumberColumn("quiet (h)", format="%.1f", help="Hours since the last reading"),
            "behind_site_h": st.column_config.NumberColumn(
                "behind site (h)", format="%.1f",
                help="Hours between this sensor's last reading and its site's newest one"),
            "battery": st.column_config.NumberColumn("battery %", format="%.0f"),
            "voltage": st.column_config.NumberColumn("mV", format="%.0f"),
            "temp": st.column_config.NumberColumn(f"°{TEMP_UNIT}", format="%.1f"),
            "humidity": st.column_config.NumberColumn("RH %", format="%.1f"),
            "lqi_24h": st.column_config.NumberColumn("LQI (24 h)", format="%.0f"),
            "readings_24h": st.column_config.NumberColumn("readings (24 h)"),
        })


# ---------------------------------------------------------------- SQL

def page_sql():
    st.subheader("SQL")
    with st.expander("Tables and examples", expanded=False):
        st.markdown(TABLES_HELP)
        example = st.selectbox("Load an example", ["", *EXAMPLES])
        if example and st.button("Use this example"):
            st.session_state["sql"] = EXAMPLES[example].strip()
    st.session_state.setdefault("sql", EXAMPLES["Hourly mean temperature per site"].strip())
    sql = st.text_area("Query (DuckDB SQL; Ctrl/Cmd+Enter to run)", key="sql", height=180)
    if not sql.strip():
        return
    t0 = time.perf_counter()
    try:
        result = query(sql)
    except duckdb.Error as e:
        st.error(str(e))
        return
    took = time.perf_counter() - t0
    st.caption(f"{len(result):,} rows · {took * 1000:.0f} ms")
    for c in result.select_dtypes("datetimetz").columns:  # show times as local wall-clock time
        result[c] = result[c].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    st.dataframe(result, hide_index=True, width="stretch")
    st.download_button("Download CSV", result.to_csv(index=False), "query.csv", "text/csv")

    if result.empty or len(result.columns) < 2:
        return
    st.markdown("**Chart**")
    cols = list(result.columns)
    numeric = list(result.select_dtypes("number").columns)
    if not numeric:
        st.caption("No numeric columns to chart.")
        return
    # Defaults: time on x if there is a time column, the first other number on y, the first text column as colour.
    times = list(result.select_dtypes(["datetime", "datetimetz"]).columns)
    texts = [c for c in cols if c not in numeric and c not in times]
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.selectbox("Type", ["line", "scatter", "bar", "histogram", "box"])
    x = c2.selectbox("x", cols, index=cols.index(times[0] if times else cols[0]))
    ys = [c for c in numeric if c != x] or numeric
    y = c3.selectbox("y", ys)
    colours = ["(none)", *[c for c in cols if c not in (x, y)]]
    default_colour = next((c for c in texts if c != x), "(none)") if times else "(none)"
    color = c4.selectbox("Colour", colours, index=colours.index(default_colour))
    color = None if color == "(none)" else color
    if kind == "histogram":
        fig = px.histogram(result, x=y, color=color)
    elif kind == "box":
        fig = px.box(result, x=color or x, y=y)
    else:
        fig = getattr(px, kind)(result.sort_values(x) if kind == "line" else result, x=x, y=y, color=color)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------- app

sidebar_status()
st.navigation([
    st.Page(page_timeseries, title="Time series", url_path="timeseries", default=True),
    st.Page(page_sensors, title="Sensors", url_path="sensors"),
    st.Page(page_sql, title="SQL", url_path="sql"),
]).run()
