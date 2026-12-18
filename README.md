# Densor

Code for a project to gather and analyze IoT sensor data: many low-cost wireless
temperature and humidity sensors in a home, logged on a Raspberry Pi and
uploaded to cloud storage for analysis.

- `logger.py`: subscribes to Zigbee2MQTT over MQTT and writes readings to a local SQLite database.
- `sync.py`: uploads each closed hour of readings to an S3-compatible bucket as Parquet, then merges each finished UTC day's hours into one daily file (`daily/date=YYYY-MM-DD.parquet`; the hourly files stay). A daily file records the hours it holds in its Parquet metadata, so readers take any hour uploaded later from its hourly file and never count a row twice.
- `tools/backfill.py`: one-off load of earlier readings (from a Zigbee2MQTT-log CSV) into the local database.
- `systemd/`: service and timer units that run both on the Pi.

Configuration is through environment variables (systemd reads `/etc/densor.env`):
`S3_BUCKET` (required for `sync.py`), `S3_PREFIX`, `S3_ENDPOINT`, `S3_ADDRESSING_STYLE`
(default `virtual`), `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `DENSOR_DB`,
`MQTT_HOST`, `MQTT_PORT`. See `densor.env.example`.

All rights reserved. See `LICENSE`.

`writeup/` contains the LaTeX source of the project writeup (`cd writeup && latexmk -pdf main.tex`).

## Exploring the data

The notebooks are `explore.py` (general plots), `system_health.py` (reporting gaps, battery, link quality, sensor spot checks) `experiment_1_closet.py` (the closet testbed) and `structure.py` (exploratory structure without labels: a raw baseline clustering of both houses, then heating response, a coupling map, a sensor-density curve and multi-sensor events), all loading data through `densor_data.py`; `densor_closet.py` holds the closet helpers and layout, and `densor_structure.py` the structure analysis. `notebooks/explore.py` is the general one, stored as a plain Python file (jupytext "percent" format) so that running it never changes a tracked file. It keeps a local copy of every site's files under `~/.cache/densor` (only new files are downloaded, and past days are merged into one file each), reads it with DuckDB and plots it. If the bucket can't be reached it uses the copy as it is. Each Pi uploads under its own prefix (`S3_PREFIX` on the Pi); the notebook lists them as `site=prefix` pairs in `S3_SITES`.

Install [uv](https://docs.astral.sh/uv/) once, and put a read-only Tigris key in `notebooks/.env`:

```
cp notebooks/densor-read.env.example notebooks/.env      # then fill in the key
```

Then, every time:

```
notebooks/start                  # or: notebooks/start explore.ipynb
```

`start` makes `notebooks/.venv` match `notebooks/uv.lock` exactly, installing or removing packages as needed. It then creates or refreshes the gitignored `.ipynb` files from the `.py` notebooks and opens JupyterLab with that environment's kernel. Add or remove a package with `uv add NAME` or `uv remove NAME` in `notebooks/`; that updates `pyproject.toml` and `uv.lock` together. If a required package is missing anyway, the notebook stops at its first cell.

Edits made in JupyterLab are saved to both the `.ipynb` and the `.py`. Outputs only ever land in the ignored `.ipynb`, so commit the `.py`.

**Explorer app.** For browsing without notebook cells, `notebooks/app` opens a Streamlit app (`notebooks/app.py`) in your browser, using the same environment, loader, `.env` and cache as the notebooks. *Browse* has *Time series* (filter by site, by text in a sensor's name or description, by sensor and by date range, then plot any of temperature, humidity, pressure, battery, voltage and link quality, averaged into buckets so long ranges stay fast) and *SQL* (run any DuckDB query against the `readings`, `sensors` and `readings_raw` tables, see the result as a table, download it as CSV, or chart it). *Analyses* has the notebooks' analyses with their settings as widgets: *System health* (an alert list of offline sensors, silent sites, low battery or voltage, weak signal, sensors reporting less than usual, stuck values and repeated dropouts, with adjustable thresholds, then the per-sensor table, reporting gaps, battery/voltage/link quality over time and the side-by-side spot check), *Experiment 1: closet* (the 3-D view, six surfaces and time series from `experiment_1_closet.py`) and *Structure* (each section of `structure.py`, recomputed for the window and site you pick, with sensors anonymous until you reveal them). The analysis code is shared, not copied: `densor_structure.py` holds the structure notebook's functions, and the closet layout (`CLOSET_MAP`, `MOVES`) lives in `densor_closet.py`. Data loads once when the app starts; *Reload data* in the sidebar syncs with the bucket again. The app listens on localhost only.

**Live tail (optional).** The bucket lags by up to an hour. To see the newest readings, set `DENSOR_LIVE` to `site=user@host` pairs (use the ZeroTier addresses). After loading the bucket, the notebook runs `sqlite3 -readonly` on each Pi over SSH for readings newer than the last uploaded one and appends them. If a Pi can't be reached it prints a message and carries on with the bucket data. SSH must work non-interactively from your account (with 1Password, that means its SSH agent is configured in `~/.ssh/config`), and the terminal that launches Jupyter needs the macOS Local Network permission.

Use a separate read-only key (Viewer role on the bucket), never the Pi's write key. `.env` and the generated `.ipynb` are gitignored.
