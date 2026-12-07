"""Export closed hours of readings to Parquet and upload them to an S3-compatible bucket.

Run hourly (see systemd/). Each hour is uploaded once, as an immutable object, and
recorded in synced_hours. A failed upload is retried on the next run.

Once a UTC day is over and all its hours are uploaded, the day's hourly objects are also merged, unchanged,
into one object, <prefix>/daily/date=YYYY-MM-DD.parquet, so that readers need one request per day instead of
24. The hourly objects are kept. A daily object lists the hours it was built from in its Parquet metadata
(densor.hours), and is never rewritten: if an hour of an already-merged day is uploaded later (a clock that
jumped back, say), readers take that hour from its hourly object.
"""

import io
import json
import os
import tempfile

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
import pyarrow as pa
import pyarrow.parquet as pq

from logger import open_db, utc_now

BUCKET = os.environ["S3_BUCKET"]
PREFIX = os.environ.get("S3_PREFIX", "densor").strip("/")
ENDPOINT = os.environ.get("S3_ENDPOINT")  # leave unset for AWS S3
# Tigris wants "virtual"; use "path" for stores that need it (e.g. a local MinIO).
ADDRESSING = os.environ.get("S3_ADDRESSING_STYLE", "virtual")

SCHEMA = pa.schema([
    ("ts_utc", pa.string()),
    ("ieee", pa.string()),
    ("temperature", pa.float64()),
    ("humidity", pa.float64()),
    ("pressure", pa.float64()),
    ("battery", pa.int64()),
    ("voltage", pa.float64()),
    ("linkquality", pa.int64()),
])


def closed_hours(db, now):
    """Hours (YYYY-MM-DDTHH, UTC) that have ended and are not yet uploaded."""
    current = now.strftime("%Y-%m-%dT%H")
    rows = db.execute(
        "SELECT DISTINCT substr(ts_utc, 1, 13) FROM readings "
        "WHERE substr(ts_utc, 1, 13) < ? "
        "AND substr(ts_utc, 1, 13) NOT IN (SELECT hour FROM synced_hours) "
        "ORDER BY 1",
        (current,),
    )
    return [r[0] for r in rows]


def export_hour(db, hour, path):
    rows = db.execute(
        "SELECT ts_utc, ieee, temperature, humidity, pressure, battery, voltage, linkquality "
        "FROM readings WHERE substr(ts_utc, 1, 13) = ? ORDER BY ts_utc",
        (hour,),
    ).fetchall()
    columns = list(zip(*rows)) if rows else [[]] * len(SCHEMA)
    table = pa.Table.from_arrays(
        [pa.array(list(col), type=f.type) for col, f in zip(columns, SCHEMA)],
        schema=SCHEMA,
    )
    pq.write_table(table, path)
    return len(rows)


def object_key(hour):
    return f"{PREFIX}/readings/date={hour[:10]}/hour={hour[11:13]}.parquet"


def daily_key(date):
    return f"{PREFIX}/daily/date={date}.parquet"


def conform(table):
    """The table with exactly SCHEMA's columns; files from before a column existed get nulls."""
    return pa.table({
        f.name: table[f.name].cast(f.type) if f.name in table.column_names else pa.nulls(len(table), f.type)
        for f in SCHEMA
    })


def days_to_compact(db, now):
    """Dates (UTC) that are over, have every hour uploaded, and are not yet merged, oldest first."""
    today = now.strftime("%Y-%m-%d")
    unfinished = {h[:10] for h in closed_hours(db, now)}  # hours whose upload failed this run
    rows = db.execute(
        "SELECT DISTINCT substr(hour, 1, 10) FROM synced_hours WHERE substr(hour, 1, 10) < ? "
        "AND substr(hour, 1, 10) NOT IN (SELECT date FROM compacted_days) ORDER BY 1",
        (today,),
    )
    return [r[0] for r in rows if r[0] not in unfinished]


def compact_day(db, s3, date):
    """Merge one day's hourly objects, as uploaded, into its daily object."""
    key = daily_key(date)
    try:
        s3.head_object(Bucket=BUCKET, Key=key)
        exists = True
    except ClientError as e:
        if e.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
            raise
        exists = False
    hours = db.execute(
        "SELECT hour, rows FROM synced_hours WHERE substr(hour, 1, 10) = ? ORDER BY hour", (date,)
    ).fetchall()
    if exists:  # merged before this database knew (e.g. a restored SD card); never overwrite it
        print(f"daily {date} already in the bucket; left as is")
        hour_list, count = None, None
    else:
        tables = [
            conform(pq.read_table(io.BytesIO(
                s3.get_object(Bucket=BUCKET, Key=object_key(h))["Body"].read())))
            for h, _ in hours
        ]
        table = pa.concat_tables(tables)
        expected = sum(n for _, n in hours)
        if table.num_rows != expected:
            print(f"daily {date}: hourly objects hold {table.num_rows} rows, synced_hours says {expected}; skipped")
            return
        hour_list = ",".join(h[11:13] for h, _ in hours)
        table = table.replace_schema_metadata({"densor.hours": hour_list})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "day.parquet")
            pq.write_table(table, path)
            s3.upload_file(path, BUCKET, key)
        count = table.num_rows
        print(f"merged {date} ({len(hours)} hours, {count} rows)")
    db.execute(
        "INSERT INTO compacted_days (date, hours, rows, uploaded_at) VALUES (?, ?, ?, ?)",
        (date, hour_list, count, utc_now().isoformat()),
    )
    db.commit()


def main():
    db = open_db()
    db.execute(
        "CREATE TABLE IF NOT EXISTS synced_hours "
        "(hour TEXT PRIMARY KEY, rows INTEGER, uploaded_at TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS compacted_days "
        "(date TEXT PRIMARY KEY, hours TEXT, rows INTEGER, uploaded_at TEXT)"
    )
    s3 = boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        config=Config(s3={"addressing_style": ADDRESSING}),
    )

    devices = [
        {"ieee": i, "name": n, "description": desc}
        for i, n, desc in db.execute("SELECT ieee, name, description FROM devices")
    ]
    s3.put_object(
        Bucket=BUCKET,
        Key=f"{PREFIX}/devices.json",
        Body=json.dumps(devices, indent=2).encode(),
        ContentType="application/json",
    )

    for hour in closed_hours(db, utc_now()):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hour.parquet")
            count = export_hour(db, hour, path)
            s3.upload_file(path, BUCKET, object_key(hour))
        db.execute(
            "INSERT INTO synced_hours (hour, rows, uploaded_at) VALUES (?, ?, ?)",
            (hour, count, utc_now().isoformat()),
        )
        db.commit()
        print(f"uploaded {hour} ({count} rows)")

    # At most a month per run, so the first run after an upgrade does not take too long; the rest follow hourly.
    for date in days_to_compact(db, utc_now())[:31]:
        compact_day(db, s3, date)


if __name__ == "__main__":
    main()
