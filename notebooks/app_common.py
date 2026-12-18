"""Shared state for the explorer app (app.py): the loaded data, queries, and the sidebar status."""
from datetime import timedelta

import pandas as pd
import streamlit as st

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


# ---------------------------------------------------------------- data

@st.cache_resource(show_spinner="Loading readings…")
def load():
    """The DuckDB connection with `readings`, `sensors` and `readings_raw`, the readings DataFrame as
    densor_data.load_readings returns it (for the analysis pages), the load timings, and when it was loaded.

    Cached for the life of the server (shared by every browser tab) until "Reload data" clears it. Analysis
    results are cached with `loaded_at` as part of their key, so a reload recomputes them.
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
    return con, df, dd.timings(), pd.Timestamp.now(tz=LOCAL_TZ)


def query(sql, params=None):
    """Run a query on its own cursor (Streamlit runs each session in its own thread) and return a DataFrame."""
    con = load()[0]
    with con.cursor() as cur:
        return cur.execute(sql, params or []).df()


def sidebar_status():
    _, _, timings, loaded_at = load()
    with st.sidebar:
        newest = query("SELECT site, max(ts) AS newest FROM readings GROUP BY site ORDER BY site")
        st.caption(f"Loaded {loaded_at:%b %-d %H:%M}. Newest reading: "
                   + ", ".join(f"{r.site} {r.newest:%b %-d %H:%M}" for r in newest.itertuples()))
        if st.button("Reload data", help="Sync the local copy with the bucket (and the live tail) and reload"):
            st.cache_data.clear()
            load.clear()
            st.rerun()
        with st.expander("Load timings"):
            st.dataframe(timings, hide_index=True)


def sensor_label(row, by):
    if by == "description" and row["description"]:
        return f"{row['site']}: {row['description']}"
    return row["name"]


