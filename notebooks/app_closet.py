"""Explorer page: Experiment 1, the closet wall-proximity testbed (the experiment_1_closet notebook).

The settings that were constants at the top of the notebook are widgets here. The layout (CLOSET_MAP, MOVES) comes
from densor_closet, and notebooks/placements.csv is used when it exists, as in the notebook.
"""
import contextlib
import io
import os
from datetime import datetime, time as dtime
from pathlib import Path

import pandas as pd
import streamlit as st

import densor_closet as dc
from app_common import LOCAL_TZ, TEMP_UNIT, load

PLACEMENTS = Path(__file__).with_name(os.environ.get("DENSOR_PLACEMENTS", "placements.csv"))
QUANTITIES = {"temperature": "Temperature", "humidity": "Relative humidity (%)",
              "abs_humidity": "Absolute humidity (g/m³)", "dew_point": "Dew point"}


@st.cache_resource(show_spinner="Building the closet grid…", max_entries=8)
def closet(loaded_at, settings):
    _, df, _, _ = load()
    s = dict(settings)
    return dc.Closet(df, dc.CLOSET_MAP, dc.MOVES, tz=LOCAL_TZ, temp_unit=TEMP_UNIT, placements=PLACEMENTS,
                     closet_cm=os.environ.get("CLOSET_CM"), **s)


def captured(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*args)
    return result, out.getvalue().strip()


def page_closet():
    st.subheader("Experiment 1: closet wall-proximity testbed")
    st.caption("The closet sensors drawn in 3-D and on each of the six surfaces (upper, floor, four walls) as seen "
               "from inside; \"upper\" covers both the ceiling and the top shelf. Deviation from the closet median "
               "brings out the wall effect on top of the shared swing. Absolute humidity and dew point separate an air "
               "leak (they drop toward the outdoor value) from a cold surface (they stay the same while RH rises). "
               "A surface needs at least 3 sensors to be filled in, and the fill is a rough interpolation.")
    _, df, _, loaded_at = load()
    rows = df[df["name"].isin(dc.CLOSET_MAP)]
    if rows.empty:
        st.warning("None of the closet sensors (CLOSET_MAP in densor_closet.py) have readings.")
        return
    first, last = rows["ts_local"].min(), rows["ts_local"].max()

    with st.sidebar:
        st.subheader("Closet settings")
        quantity = st.selectbox("Quantity", list(QUANTITIES), format_func=QUANTITIES.get)
        show = st.radio("Colour shows", ["absolute", "deviation"], horizontal=True,
                        format_func={"absolute": "values", "deviation": "deviation from median"}.get)
        latest = st.checkbox("Show the latest time", True)
        at = None
        if not latest:
            d = st.date_input("Date", last.date(), min_value=first.date(), max_value=last.date())
            t = st.time_input("Time", dtime(7, 30))
            at = str(datetime.combine(d, t))
        anim_days = st.slider("Time slider length (days)", 1, 14, 2)
        frame_every = st.selectbox("Slider step", ["30min", "1h", "2h", "3h", "6h"], index=1)
        avg = st.selectbox("Smoothing", [None, 1, 3, 6, 12, 24],
                           format_func=lambda h: "single readings" if h is None else f"{h} h trailing mean")
        exterior = st.multiselect("Exterior walls", ["north", "east", "south", "west"])
        cal = st.checkbox("Subtract offsets from a calibration window",
                          help="A period when all closet sensors sat side by side")
        cal_window = None
        if cal:
            c1, c2 = st.columns(2)
            cs = c1.date_input("From", first.date(), key="cal_d0")
            ce = c2.date_input("To", (first + pd.Timedelta(days=1)).date(), key="cal_d1")
            cal_window = (str(cs), str(ce))
        with st.expander("Grid"):
            bin_ = st.selectbox("Time grid", ["1min", "5min", "15min"], index=1)
            max_hold = st.selectbox("Hold a reading for at most", ["30min", "1h", "2h", "4h"], index=2)
            surface_tol = st.slider("On a surface within (fraction of size)", 0.05, 0.5, 0.2, 0.05)

    settings = (("quantity", quantity), ("show", show), ("cal_window", cal_window), ("bin", bin_),
                ("max_hold", max_hold), ("anim_days", anim_days), ("frame_every", frame_every), ("at", at),
                ("avg_hours", avg), ("surface_tol", surface_tol), ("exterior", tuple(exterior)))
    c = closet(loaded_at, settings)

    table, msg = captured(c.describe)
    st.caption(msg.replace("\n", " · ").replace("CLOSET_MAP", "the closet map").replace("MAX_HOLD", "the hold limit")
               .replace("CAL_WINDOW", "a calibration window"))
    st.dataframe(table, width="stretch")

    tab_3d, tab_surf, tab_time = st.tabs(["3-D view", "Six surfaces", "Over time"])
    with tab_3d:
        with st.spinner("Drawing…"):
            st.plotly_chart(c.figure_3d(), width="stretch")
    with tab_surf:
        with st.spinner("Drawing…"):
            st.plotly_chart(c.figure_surfaces(), width="stretch")
    with tab_time:
        st.caption("Per-sensor values over the slider period: a leak shows up as the odd sensor dipping on particular "
                   "nights; an offset is a constant gap. Below, absolute-humidity deviation against temperature "
                   "deviation: a tight line means humidity mostly follows temperature (coupling or offsets), a cloud "
                   "means it carries separate information.")
        st.plotly_chart(c.figure_timeseries(), width="stretch")
        fig, corr = captured(c.figure_humidity_vs_temperature)
        st.plotly_chart(fig, width="stretch")
        st.code(corr, language=None)
