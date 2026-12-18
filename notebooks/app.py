"""Densor explorer: a Streamlit app for browsing the readings and querying them with SQL.

Start it with `notebooks/app` (or `uv run streamlit run app.py` in notebooks/). Data comes from the same
loader as the notebooks (`densor_data`), so the local copy of the bucket, the live tail and every environment
variable (DENSOR_OFFLINE, DENSOR_LIVE, TEMP_UNIT, ...) work the same way here.

Pages (one module each):
- Browse (app_browse.py): Time series, filtered by site, sensor (name or description) and date range, plotted on one
  time axis; SQL, any DuckDB query against the loaded tables, with a table, CSV download and a chart.
- Analyses, the notebooks' analyses with their settings as widgets: System health (app_health.py: alerts for offline
  sensors, silent sites, low battery or voltage, weak signal, reporting less, stuck values and dropouts, plus the
  system_health notebook's gaps, battery/voltage/link-quality and spot check); Experiment 1: closet (app_closet.py,
  from experiment_1_closet); Structure (app_structure.py, from structure, through densor_structure).
"""
import streamlit as st

st.set_page_config(page_title="Densor explorer", layout="wide")

from app_browse import page_sql, page_timeseries  # noqa: E402 (set_page_config must come first)
from app_closet import page_closet  # noqa: E402
from app_common import sidebar_status  # noqa: E402
from app_health import page_health  # noqa: E402
from app_structure import page_structure  # noqa: E402

sidebar_status()
st.navigation({
    "Browse": [
        st.Page(page_timeseries, title="Time series", url_path="timeseries", default=True),
        st.Page(page_sql, title="SQL", url_path="sql"),
    ],
    "Analyses": [
        st.Page(page_health, title="System health", url_path="health"),
        st.Page(page_closet, title="Experiment 1: closet", url_path="closet"),
        st.Page(page_structure, title="Structure", url_path="structure"),
    ],
}).run()
