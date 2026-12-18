"""Explorer pages for browsing: time series and ad hoc SQL."""
import time
from datetime import timedelta

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app_common import BUCKETS, HEARTBEAT, LOCAL_TZ, MAX_POINTS_PER_SENSOR, METRICS, EXAMPLES, TABLES_HELP, query, sensor_label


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
