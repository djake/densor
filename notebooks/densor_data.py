"""Shared data loading for the Densor notebooks.

Keeps a local copy of every site's readings from the Tigris bucket (only new files are downloaded, one per
day for past days), reads it with DuckDB, optionally adds a live tail from each Pi over SSH, and returns one
pandas DataFrame. Every step is timed; call `report()` (or `timings()`) after loading to see where the time went.

    import densor_data as dd
    con, roots = dd.connect()
    df = dd.load_readings(con, roots)
    dd.report()

Configuration is by environment variable (or notebooks/.env): S3_BUCKET, S3_ENDPOINT, S3_SITES, AWS_*,
DENSOR_LOCAL_DIR, DENSOR_LIVE, DENSOR_REMOTE_DB, TEMP_UNIT, and for the caches DENSOR_CACHE_DIR
(default ~/.cache/densor), DENSOR_LIVE_TTL (seconds, default 600), DENSOR_REFRESH=1 (skip the live cache),
DENSOR_OFFLINE=1 (do not contact the bucket) and DENSOR_REFRESH_BUCKET=1 (re-download everything).
"""
import fcntl
import json
import os
import shlex
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

# Imported here, not where they are used, so that a missing package stops the notebook at once instead of
# quietly falling back to something slower. Start Jupyter with notebooks/start to get them all.
import boto3
import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.config import Config
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))  # notebooks/.env next to this file
load_dotenv()                                  # and the usual search from the working directory

LOCAL_TZ = "America/New_York"
TEMP_UNIT = os.environ.get("TEMP_UNIT", "F").upper()  # "F" or "C"; readings are stored in Celsius
COLUMNS = ["site", "ts_utc", "ieee", "name", "description",
           "temperature", "humidity", "pressure", "battery", "voltage", "linkquality"]
REMOTE_DB = os.environ.get("DENSOR_REMOTE_DB", "/var/lib/densor/densor.db")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
            "-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/cm-densor-%C",
            "-o", "ControlPersist=900"]  # keep the connection open across reloads
SETTLE_DAYS = 2  # hourly files of UTC days at least this old are merged into one file in the local copy


# ---------------------------------------------------------------- timing

_TIMINGS = []


@contextmanager
def timed(step, **info):
    """Time a block. Extra keyword arguments are recorded with it; the block may add more through the dict it yields."""
    record = {"step": step, **info}
    start = time.perf_counter()
    try:
        yield record
    except Exception as e:
        record["error"] = (str(e).strip().splitlines() or [type(e).__name__])[-1][:120]
        raise
    finally:
        record["seconds"] = round(time.perf_counter() - start, 3)
        _TIMINGS.append(record)


def reset_timings():
    _TIMINGS.clear()


def timings():
    """Every timed step so far, as a DataFrame (step, seconds, and whatever detail the step recorded)."""
    cols = ["step", "seconds"]
    df = pd.DataFrame(_TIMINGS)
    if df.empty:
        return pd.DataFrame(columns=cols)
    return df[cols + [c for c in df.columns if c not in cols]]


def report():
    """Print the timings, slowest first, and the total."""
    df = timings()
    if df.empty:
        print("no timings recorded")
        return
    total = df.loc[df["step"] == "load_readings total", "seconds"]
    print(df.sort_values("seconds", ascending=False).to_string(index=False))
    if len(total):
        print(f"\ntotal: {total.iloc[-1]:.2f} s")


# ---------------------------------------------------------------- connection

def sites():
    """site -> bucket prefix, from S3_SITES ("ch=densor-ch,sr=densor-sr")."""
    return dict(p.split("=", 1) for p in os.environ.get("S3_SITES", "ch=densor-ch,sr=densor-sr").split(","))


def cache_dir():
    path = Path(os.environ.get("DENSOR_CACHE_DIR", "~/.cache/densor")).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def mirror_dir():
    return cache_dir() / "bucket"


def connect():
    """An in-memory DuckDB connection, and `roots`: site -> its folder in the local copy of the bucket.

    After `load_readings`, the connection has a table `readings` with every site's uploaded and live rows.
    """
    with timed("connect"):
        con = duckdb.connect()
        con.execute("SET TimeZone = 'UTC'")
        roots = {site: str(mirror_dir() / site) for site in sites()}
    return con, roots


# ---------------------------------------------------------------- bucket

class _S3:
    """The bucket (S3_BUCKET at S3_ENDPOINT), through boto3."""

    def __init__(self):
        endpoint = os.environ.get("S3_ENDPOINT", "t3.storage.dev")
        self.bucket = os.environ.get("S3_BUCKET", "densor")
        self.client = boto3.client(
            "s3", endpoint_url=endpoint if "://" in endpoint else f"https://{endpoint}",
            region_name=os.environ.get("AWS_REGION", "auto"),
            config=Config(s3={"addressing_style": os.environ.get("S3_ADDRESSING_STYLE", "virtual")},
                          max_pool_connections=32, connect_timeout=5, retries={"max_attempts": 2}))

    def list(self, prefix, start_after=""):
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix, StartAfter=start_after)
        return [o["Key"] for page in pages for o in page.get("Contents", [])]

    def get(self, key):
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()


class _Dir:
    """A local folder with the bucket's layout (DENSOR_LOCAL_DIR), for testing without the bucket."""

    def __init__(self, root):
        self.root = Path(root)

    def list(self, prefix, start_after=""):
        keys = (p.relative_to(self.root).as_posix() for p in (self.root / prefix).rglob("*") if p.is_file())
        return sorted(k for k in keys if k > start_after)

    def get(self, key):
        return (self.root / key).read_bytes()


def _source():
    local_dir = os.environ.get("DENSOR_LOCAL_DIR")
    return _Dir(local_dir) if local_dir else _S3()


def _hours_in(daily_file):
    """The hours ("00", "01", ...) a daily file was merged from, from its Parquet metadata."""
    meta = pq.read_schema(daily_file).metadata or {}
    return set(meta.get(b"densor.hours", b"").decode().split(","))


def _compact_local(site_dir, date):
    """Merge a settled day's hourly files in the local copy into one daily file, as the Pi does in the bucket."""
    hourly = sorted((site_dir / "readings" / f"date={date}").glob("hour=*.parquet"))
    if not hourly:
        return
    table = pa.concat_tables([pq.read_table(f) for f in hourly], promote_options="default")
    hours = ",".join(f.stem[len("hour="):] for f in hourly)
    dest = site_dir / "daily" / f"date={date}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    pq.write_table(table.replace_schema_metadata({"densor.hours": hours}), tmp)
    os.replace(tmp, dest)
    for f in hourly:
        f.unlink()


def sync_site(src, site, prefix, full_list=False, workers=16):
    """Bring one site's local copy up to date with the bucket.

    The local copy holds, for each UTC day, either the hourly files, or the daily file plus any hourly files
    of that day the daily file was not built from, so every reading is in exactly one file and reading the
    whole folder never counts a row twice. Bucket objects are never rewritten, so a file on disk never needs
    fetching again. Hourly files of days older than SETTLE_DAYS are merged locally too, so the copy stays
    small even if the Pi has not merged them in the bucket yet; a daily file merged here and one merged on
    the Pi hold the same rows.

    Only bucket keys after the newest daily file are listed, except on a full listing (the first sync, then
    once a day), which also finds hours uploaded late for days that are already merged.
    """
    site_dir = mirror_dir() / site
    site_dir.mkdir(parents=True, exist_ok=True)

    def local(key):
        return site_dir / key[len(prefix) + 1:]

    def fetch(key):
        dest = local(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        try:
            tmp.write_bytes(src.get(key))
            os.replace(tmp, dest)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            return f"{key}: {e}"

    def fetch_all(keys, step):
        if not keys:
            return
        with timed(step, site=site, files=len(keys)) as t:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                failed = [r for r in pool.map(fetch, keys) if r]
            t["failed"] = len(failed)
        for msg in failed[:3]:
            print("could not download", msg)

    with timed("list", site=site, full=full_list) as t:
        daily = src.list(f"{prefix}/daily/")
        # The Pi merges a day only once all its hours are uploaded, so older hours can only come from a clock
        # that jumped. Days merged here do not count (the Pi may still be catching up on them), nor do days
        # that have not ended here (a Pi clock running ahead).
        today = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
        dates = [d for d in (k.rsplit("date=", 1)[1][:10] for k in daily) if d < today]
        start = "" if full_list or not dates else f"{prefix}/readings/date={max(dates)}/~"  # "~" sorts after hour=
        hourly = src.list(f"{prefix}/readings/", start)
        t["files"] = len(daily) + len(hourly)

    fetch_all([k for k in daily if not local(k).exists()], "download daily")

    covered = {}  # date -> hours in its local daily file (empty when there is none)

    def is_covered(date, hour):
        if date not in covered:
            f = site_dir / "daily" / f"date={date}.parquet"
            covered[date] = _hours_in(f) if f.exists() else set()
        return hour in covered[date]

    # Hourly files already merged into a daily file: drop them locally, and do not download them.
    for f in site_dir.glob("readings/date=*/hour=*.parquet"):
        if is_covered(f.parent.name[len("date="):], f.stem[len("hour="):]):
            f.unlink()
    todo = []
    for k in hourly:
        date, hour = k.split("date=", 1)[1][:10], k.rsplit("hour=", 1)[1][:2]
        if not local(k).exists() and not is_covered(date, hour):
            todo.append(k)
    fetch_all(todo, "download hourly")

    settled = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=SETTLE_DAYS)).strftime("%Y-%m-%d")
    with timed("merge locally", site=site) as t:
        merged = 0
        for d in sorted(site_dir.glob("readings/date=*")):
            date = d.name[len("date="):]
            if date < settled and not (site_dir / "daily" / f"date={date}.parquet").exists():
                _compact_local(site_dir, date)
                merged += 1
            if not any(d.iterdir()):
                d.rmdir()
        t["days"] = merged

    try:
        devices = src.get(f"{prefix}/devices.json")
        (site_dir / "devices.json.tmp").write_bytes(devices)
        os.replace(site_dir / "devices.json.tmp", site_dir / "devices.json")
    except Exception as e:
        print(f"{site}: devices.json not refreshed ({e})")


def sync_bucket(rebuild=False):
    """Update every site's local copy from the bucket, in parallel. On failure, carry on with what is on disk.

    Returns the sites whose bucket could not be reached ("all" if none could).
    """
    if rebuild and mirror_dir().exists():
        shutil.rmtree(mirror_dir())
    stamp = mirror_dir() / ".full-list"
    full = not stamp.exists() or time.time() - stamp.stat().st_mtime > 86400
    with timed("sync total"):
        try:
            src = _source()
            with ThreadPoolExecutor() as pool:
                futures = {site: pool.submit(sync_site, src, site, prefix, full) for site, prefix in sites().items()}
            errors = {site: f.exception() for site, f in futures.items() if f.exception()}
        except Exception as e:
            errors = {"all": e}
        for site, e in errors.items():
            print(f"bucket not reached for {site} ({e}); using the local copy")
        if full and not errors:
            stamp.touch()
    return set(errors)


def _bucket_query(roots):
    parts = []
    for site, root in roots.items():
        files = [g for g in (f"{root}/daily/date=*.parquet", f"{root}/readings/date=*/hour=*.parquet")
                 if next(Path(root).glob(g[len(root) + 1:]), None)]
        if not files or not Path(f"{root}/devices.json").exists():
            print(f"skipping {site}: nothing in the local copy")
            continue
        # union_by_name: files from before a column existed (pressure, voltage) still load
        parts.append(f"""
            SELECT '{site}' AS site, r.*, d.name, d.description
            FROM read_parquet({files}, union_by_name = true) r
            LEFT JOIN read_json('{root}/devices.json') d USING (ieee)""")
    return " UNION ALL BY NAME ".join(parts)


# ---------------------------------------------------------------- live tail

def live_hosts():
    """site -> ssh host, from DENSOR_LIVE ("ch=densor@10.0.0.1,sr=densor@10.0.0.2"); empty when unset."""
    return dict(p.split("=", 1) for p in os.environ.get("DENSOR_LIVE", "").split(",") if p)


def _ssh_rows(site, host, after):
    sql = ("SELECT r.ts_utc, r.ieee, d.name, d.description, r.temperature, r.humidity, "
           "r.pressure, r.battery, r.voltage, r.linkquality FROM readings r LEFT JOIN devices d USING (ieee) "
           f"WHERE r.ts_utc > '{after}' ORDER BY r.ts_utc")
    cmd = f"sqlite3 -readonly -json {shlex.quote(REMOTE_DB)} {shlex.quote(sql)}"
    out = subprocess.run(["ssh", *SSH_OPTS, host, cmd], capture_output=True, text=True, timeout=30)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or f"ssh exited {out.returncode}")
    rows = json.loads(out.stdout) if out.stdout.strip() else []
    return pd.DataFrame(rows).assign(site=site).reindex(columns=COLUMNS), len(out.stdout)


def _cache_read(site, after, ttl):
    """Cached live rows for this site if they are younger than `ttl` seconds and were fetched for the same `after`."""
    meta_path = cache_dir() / f"{site}.live.json"
    try:
        meta = json.loads(meta_path.read_text())
        if meta["after"] != str(after) or time.time() - meta["fetched_at"] > ttl:
            return None
        if meta["rows"] == 0:
            return pd.DataFrame(columns=COLUMNS)
        return pd.read_parquet(cache_dir() / f"{site}.live.parquet").reindex(columns=COLUMNS)
    except (OSError, ValueError, KeyError):
        return None


def _cache_write(site, after, frame):
    d = cache_dir()
    if len(frame):
        tmp = d / f"{site}.live.parquet.tmp"
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, d / f"{site}.live.parquet")
    tmp = d / f"{site}.live.json.tmp"
    tmp.write_text(json.dumps({"fetched_at": time.time(), "after": str(after), "rows": len(frame)}))
    os.replace(tmp, d / f"{site}.live.json")


def live_rows(site, host, after, ttl=None, refresh=False):
    """Readings newer than `after` from one Pi, from the on-disk cache when it is fresh enough.

    The cache is reused only while it is younger than `ttl` seconds (DENSOR_LIVE_TTL, default 600) and was
    fetched for the same `after`, so a new hourly upload in the bucket triggers a fresh pull. Failures are
    not cached. `refresh=True` (or DENSOR_REFRESH=1) skips the cache.
    """
    ttl = float(os.environ.get("DENSOR_LIVE_TTL", 600)) if ttl is None else ttl
    refresh = refresh or os.environ.get("DENSOR_REFRESH") == "1"
    with timed("live", site=site) as t:
        cached = None if refresh else _cache_read(site, after, ttl)
        if cached is not None:
            t.update(source="cache", rows=len(cached))
            return cached
        frame, nbytes = _ssh_rows(site, host, after)
        t.update(source="ssh", rows=len(frame), bytes=nbytes)
        _cache_write(site, after, frame)
        return frame


# ---------------------------------------------------------------- everything together

def load_readings(con, roots, live=True, ttl=None, refresh=False, offline=None, rebuild=False):
    """All readings as one DataFrame, with ts (UTC), ts_local, name, temp (in TEMP_UNIT) and description added.

    offline=True (or DENSOR_OFFLINE=1) uses the local copy as it is; rebuild=True (or DENSOR_REFRESH_BUCKET=1)
    downloads it again from scratch.
    """
    reset_timings()
    offline = offline or os.environ.get("DENSOR_OFFLINE") == "1"
    rebuild = rebuild or os.environ.get("DENSOR_REFRESH_BUCKET") == "1"
    with timed("load_readings total"):
        with open(cache_dir() / "lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # another notebook may be updating the local copy
            unreached = set() if offline else sync_bucket(rebuild=rebuild)
            with timed("read") as t:
                query = _bucket_query(roots)
                con.execute(f"CREATE OR REPLACE TABLE readings AS {query}" if query else """
                    CREATE OR REPLACE TABLE readings (site VARCHAR, ts_utc VARCHAR, ieee VARCHAR, name VARCHAR,
                        description VARCHAR, temperature DOUBLE, humidity DOUBLE, pressure DOUBLE, battery BIGINT,
                        voltage DOUBLE, linkquality BIGINT)""")
                t["rows"] = con.execute("SELECT count(*) FROM readings").fetchall()[0][0]
        if live and live_hosts():
            # Uploaded hours are complete, so anything newer than the newest bucket row is not in the bucket.
            newest = dict(con.execute("SELECT site, max(ts_utc) FROM readings GROUP BY site").fetchall())

            def pull(site, host):
                after = newest.get(site)
                if after is None and (offline or unreached & {site, "all"}):
                    # Without the bucket this would pull the Pi's whole history over SSH, which is slow.
                    return None, f"live {site}: skipped (no readings from the bucket to continue from)"
                after = after or "0000"  # a new site that has not uploaded anything yet
                try:
                    extra = live_rows(site, host, after, ttl=ttl, refresh=refresh)
                    return extra, f"live {site}: {len(extra)} readings newer than {after}"
                except Exception as e:  # Pi unreachable, ssh denied, old schema, ...
                    return None, f"live {site}: skipped ({e})"

            with timed("live total"), ThreadPoolExecutor() as pool:  # the Pis in parallel
                results = list(pool.map(lambda kv: pull(*kv), live_hosts().items()))
            for extra, msg in results:
                print(msg)
                if extra is not None and len(extra):
                    con.register("live_rows", extra)
                    con.execute("INSERT INTO readings BY NAME SELECT * FROM live_rows")
                    con.unregister("live_rows")
        with timed("postprocess"):
            # Which devices to drop is decided per device (a few dozen), and the rows are dropped in DuckDB.
            devices = con.execute("SELECT DISTINCT ieee, name FROM readings").df()
            # Zigbee2MQTT's default friendly name for a new device is its IEEE address, so that counts as unnamed too.
            unnamed = devices["name"].isna() | devices["name"].astype(str).str.fullmatch(r"0x[0-9a-fA-F]{16}")
            # Devices with no friendly name are strays (a bulb that tried to join, say), and DENSOR_IGNORE lists more
            # (comma-separated names or IEEE addresses). Readings already logged for them are dropped here.
            ignore = {x.strip() for x in os.environ.get("DENSOR_IGNORE", "").split(",") if x.strip()}
            drop = devices["name"].isin(ignore) | devices["ieee"].isin(ignore)
            if os.environ.get("DENSOR_KEEP_UNNAMED", "0") != "1":
                drop |= unnamed
            dropped = devices[drop]
            con.register("dropped", dropped)
            if len(dropped):
                n = con.execute("SELECT count(*) FROM readings r JOIN dropped d ON r.ieee = d.ieee "
                                "AND r.name IS NOT DISTINCT FROM d.name").fetchall()[0][0]
                print(f"ignored {n} readings from: {sorted(dropped['name'].fillna(dropped['ieee']).unique())}")
            rel = con.sql("""
                SELECT r.* EXCLUDE (name, ts_utc), r.ts_utc, coalesce(r.name, r.ieee) AS name,
                       r.ts_utc::TIMESTAMPTZ AS ts
                FROM readings r
                WHERE NOT EXISTS (SELECT 1 FROM dropped d WHERE d.ieee = r.ieee AND d.name IS NOT DISTINCT FROM r.name)
                ORDER BY ts""")
            # Through Arrow: with pandas 3 the strings stay Arrow-backed, about ten times faster than .df().
            df = (rel.to_arrow_table() if hasattr(rel, "to_arrow_table") else rel.fetch_arrow_table()).to_pandas()
            df = df.reindex(columns=COLUMNS + ["ts"])
            con.unregister("dropped")
            df["ts_local"] = df["ts"].dt.tz_convert(LOCAL_TZ)
            df["temp"] = df["temperature"] * 9 / 5 + 32 if TEMP_UNIT == "F" else df["temperature"]  # `temperature` stays in Celsius
            df["description"] = df["description"].fillna("")
    return df
