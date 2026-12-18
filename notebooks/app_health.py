"""Explorer page: system health (the system_health notebook, plus an alert list).

Alerts are judged against each site's newest reading rather than the clock, so a bucket that lags by up to an hour
(no live tail) doesn't make every sensor look offline; a whole site going quiet is its own alert.
"""
import contextlib
import io
from datetime import datetime, time as dtime

import pandas as pd
import plotly.express as px
import streamlit as st

import densor_health
from app_common import LOCAL_TZ, TEMP_UNIT, load, query

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}
SEVERITY_COLOUR = {"critical": "rgba(220, 50, 50, .22)", "warning": "rgba(240, 170, 0, .22)", "info": ""}


def sensor_health():
    """One row per sensor with what the alerts need, each window measured back from its site's newest reading."""
    return query("""
        WITH site AS (SELECT site, max(ts) AS site_newest FROM readings GROUP BY site)
        SELECT r.site, r.name, max(r.description) AS description, max(r.ts) AS last_seen, any_value(s.site_newest) AS site_newest,
               arg_max(r.temp, r.ts) FILTER (WHERE r.temp IS NOT NULL) AS temp,
               arg_max(r.humidity, r.ts) FILTER (WHERE r.humidity IS NOT NULL) AS humidity,
               arg_max(r.battery, r.ts) FILTER (WHERE r.battery IS NOT NULL) AS battery,
               arg_min(r.battery, r.ts) FILTER (WHERE r.battery IS NOT NULL
                                                 AND r.ts > s.site_newest - INTERVAL 7 days) AS battery_7d_ago,
               arg_max(r.voltage, r.ts) FILTER (WHERE r.voltage IS NOT NULL) AS voltage,
               median(r.linkquality) FILTER (WHERE r.ts > s.site_newest - INTERVAL 1 day) AS lqi_24h,
               min(r.linkquality) FILTER (WHERE r.ts > s.site_newest - INTERVAL 1 day) AS lqi_min_24h,
               count(*) FILTER (WHERE r.ts > s.site_newest - INTERVAL 1 day) AS readings_24h,
               count(*) FILTER (WHERE r.ts > s.site_newest - INTERVAL 8 days
                                  AND r.ts <= s.site_newest - INTERVAL 1 day) / 7.0 AS readings_per_day_before,
               count(r.temperature) FILTER (WHERE r.ts > s.site_newest - INTERVAL 1 day) AS temp_readings_24h,
               stddev_pop(r.temperature) FILTER (WHERE r.ts > s.site_newest - INTERVAL 1 day) AS temp_sd_24h,
               min(r.ts) AS first_seen, count(*) AS readings
        FROM readings r JOIN site s USING (site)
        GROUP BY r.site, r.name""").merge(query("""
        WITH site AS (SELECT site, max(ts) AS site_newest FROM readings GROUP BY site)
        SELECT site, name, count(*) FILTER (WHERE gap > ?::INTERVAL) AS long_gaps_7d
        FROM (SELECT r.site, r.name, r.ts - lag(r.ts) OVER (PARTITION BY r.site, r.name ORDER BY r.ts) AS gap, s.site_newest, r.ts
              FROM readings r JOIN site s USING (site))
        WHERE ts > site_newest - INTERVAL 7 days
        GROUP BY ALL""", [f"{st.session_state.get('offline_h', 2.0)} hours"]), on=["site", "name"], how="left")


def alerts(h, now, *, offline_h, site_stale_h, battery_pct, voltage_mv, lqi_min, flaky_ratio, gaps_min):
    rows = []

    def add(r, severity, issue, detail):
        rows.append({"severity": severity, "site": r.site, "description": r.description or r.name, "issue": issue,
                     "detail": detail, "name": r.name})

    for site, newest in h.groupby("site")["site_newest"].max().items():
        age = (now - newest).total_seconds() / 3600
        if age > site_stale_h:
            rows.append({"severity": "critical", "site": site, "description": "(whole site)", "issue": "site silent",
                         "detail": f"newest reading from {site} is {age:.1f} h old ({newest.tz_convert(LOCAL_TZ):%b %-d %H:%M}): "
                                   "the Pi, its network or its upload may be down",
                         "name": ""})
    for r in h.itertuples():
        behind = (r.site_newest - r.last_seen).total_seconds() / 3600
        if behind > offline_h:
            add(r, "critical" if behind > 24 else "warning", "offline",
                f"last reading {r.last_seen.tz_convert(LOCAL_TZ):%b %-d %H:%M}, {behind:.1f} h before the site's newest")
            continue  # the other checks describe a sensor that is still reporting
        if pd.notna(r.battery) and r.battery <= battery_pct:
            add(r, "critical" if r.battery <= battery_pct / 4 else "warning", "low battery", f"{r.battery:.0f} %")
        # Mains devices (the plugs) report line voltage in volts and no battery, so only battery sensors count here.
        if pd.notna(r.battery) and pd.notna(r.voltage) and r.voltage < voltage_mv:
            add(r, "warning", "low voltage", f"{r.voltage:.0f} mV")
        if pd.notna(r.battery) and pd.notna(r.battery_7d_ago) and r.battery_7d_ago - r.battery >= 15:
            add(r, "info", "battery falling", f"{r.battery_7d_ago:.0f} % → {r.battery:.0f} % in the last 7 days")
        if pd.notna(r.lqi_24h) and r.lqi_24h < lqi_min:
            add(r, "warning", "weak signal", f"median link quality {r.lqi_24h:.0f} over the last day "
                                             f"(lowest {r.lqi_min_24h:.0f})")
        if r.readings_per_day_before >= 10 and r.readings_24h < flaky_ratio * r.readings_per_day_before:
            add(r, "warning", "reporting less", f"{r.readings_24h} readings in the last day against "
                                                f"{r.readings_per_day_before:.0f} a day the week before")
        if r.temp_readings_24h >= 10 and r.temp_sd_24h == 0:
            add(r, "warning", "stuck value", f"temperature unchanged across {r.temp_readings_24h} readings in the last day")
        if pd.notna(r.long_gaps_7d) and r.long_gaps_7d >= gaps_min:
            add(r, "info", "dropouts", f"silent for more than {offline_h:g} h {int(r.long_gaps_7d)} times in the last 7 days")
    out = pd.DataFrame(rows, columns=["severity", "site", "description", "issue", "detail", "name"])
    return out.sort_values(["severity", "site", "description"], key=lambda c: c.map(SEVERITY_ORDER) if c.name == "severity" else c)


def page_health():
    st.subheader("System health")
    _, df, _, loaded_at = load()
    now = pd.Timestamp.now(tz=LOCAL_TZ)

    with st.sidebar:
        st.subheader("Alert thresholds")
        offline_h = st.number_input("Offline after (h)", 0.5, 72.0, 2.0, 0.5, key="offline_h",
                                    help="Sensors send an hourly heartbeat, so 2 h without a reading means two were missed")
        site_stale_h = st.number_input("Site silent after (h)", 0.5, 72.0, 3.0, 0.5,
                                       help="Without the live tail the bucket lags up to an hour behind")
        battery_pct = st.number_input("Low battery at or below (%)", 0, 100, 20, 5)
        voltage_mv = st.number_input("Low voltage below (mV)", 0, 4000, 2500, 50,
                                     help="Only sensors that report voltage. A CR2477/CR2450 cell is 3.0 V new")
        lqi_min = st.number_input("Weak signal below (median LQI, 24 h)", 0, 255, 40, 5)
        flaky_ratio = st.slider("Reporting less: last day under this share of its usual rate", 0.1, 1.0, 0.5, 0.05)
        gaps_min = st.number_input("Dropouts: at least this many silences in 7 days", 1, 50, 3)

    h = sensor_health()
    sites = st.multiselect("Sites", sorted(h["site"].unique()), default=sorted(h["site"].unique()))
    h = h[h["site"].isin(sites)]
    a = alerts(h, now, offline_h=offline_h, site_stale_h=site_stale_h, battery_pct=battery_pct, voltage_mv=voltage_mv,
               lqi_min=lqi_min, flaky_ratio=flaky_ratio, gaps_min=gaps_min)

    cols = st.columns(5)
    cols[0].metric("Sensors", len(h))
    cols[1].metric("Offline", int((a["issue"] == "offline").sum()))
    cols[2].metric("Low battery or voltage", int(a["issue"].isin(["low battery", "low voltage"]).sum()))
    cols[3].metric("Weak signal", int((a["issue"] == "weak signal").sum()))
    cols[4].metric("Other warnings", int((~a["issue"].isin(["offline", "low battery", "low voltage", "weak signal"])
                                          & (a["severity"] != "info")).sum()))
    newest = h.groupby("site")["site_newest"].max()
    st.caption("Newest reading: " + ", ".join(
        f"{s} {t.tz_convert(LOCAL_TZ):%b %-d %H:%M} ({(now - t).total_seconds() / 3600:.1f} h ago)" for s, t in newest.items())
        + f". Data loaded {loaded_at:%b %-d %H:%M}; use Reload data in the sidebar for newer readings.")

    st.markdown("**Alerts**")
    if a.empty:
        st.success("No alerts at these thresholds.")
    else:
        st.dataframe(a.style.apply(lambda r: [f"background-color: {SEVERITY_COLOUR[r['severity']]}"] * len(r), axis=1),
                     hide_index=True, width="stretch")

    st.markdown("**All sensors**")
    h = h.assign(behind_site_h=(h["site_newest"] - h["last_seen"]).dt.total_seconds() / 3600)
    cols = ["site", "description", "name", "last_seen", "behind_site_h", "temp", "humidity", "battery", "voltage",
            "lqi_24h", "readings_24h", "readings_per_day_before", "long_gaps_7d", "first_seen", "readings"]
    st.dataframe(
        h.sort_values(["site", "description"])[cols], hide_index=True, width="stretch",
        column_config={
            "last_seen": st.column_config.DatetimeColumn("last seen", format="MMM D HH:mm", timezone=LOCAL_TZ),
            "first_seen": st.column_config.DatetimeColumn("first seen", format="MMM D", timezone=LOCAL_TZ),
            "behind_site_h": st.column_config.NumberColumn(
                "behind site (h)", format="%.1f",
                help="Hours between this sensor's last reading and its site's newest one"),
            "temp": st.column_config.NumberColumn(f"°{TEMP_UNIT}", format="%.1f"),
            "humidity": st.column_config.NumberColumn("RH %", format="%.1f"),
            "battery": st.column_config.NumberColumn("battery %", format="%.0f"),
            "voltage": st.column_config.NumberColumn("voltage", format="%.0f",
                                                     help="mV for battery sensors; volts (mains) for the plugs"),
            "lqi_24h": st.column_config.NumberColumn("LQI (24 h median)", format="%.0f"),
            "readings_24h": st.column_config.NumberColumn("readings (24 h)"),
            "readings_per_day_before": st.column_config.NumberColumn("per day, week before", format="%.0f"),
            "long_gaps_7d": st.column_config.NumberColumn("dropouts (7 d)"),
        })

    tab_gaps, tab_power, tab_spot = st.tabs(["Reporting gaps", "Battery, voltage and link quality", "Spot check"])
    names = h["name"].tolist()
    label = dict(zip(h["name"], h["site"] + ": " + h["description"].where(h["description"] != "", h["name"])))
    sub = df[df["name"].isin(names)]

    with tab_gaps:
        st.caption("Sensors report on change plus an hourly heartbeat, so a long gap means no change, not missing data, "
                   "up to about an hour.")
        days = st.slider("Last days", 1, 60, 14, key="gap_days")
        recent = sub[sub["ts"] > sub["ts"].max() - pd.Timedelta(days=days)].sort_values("ts")
        gap_s = recent.groupby("name")["ts"].diff().dt.total_seconds()
        g = recent.assign(gap_s=gap_s, sensor=recent["name"].map(label)).dropna(subset=["gap_s"])
        stats = g.groupby("sensor")["gap_s"].describe(percentiles=[.5, .9, .99]).round(1)
        st.dataframe(stats, width="stretch")
        st.plotly_chart(px.histogram(g, x="gap_s", color="sensor", log_y=True, nbins=60,
                                     title="Seconds between readings").update_layout(showlegend=False), width="stretch")

    with tab_power:
        metric = st.radio("Show", ["battery", "voltage", "linkquality"], horizontal=True,
                          format_func={"battery": "Battery (%)", "voltage": "Voltage (mV)",
                                       "linkquality": "Link quality"}.get)
        p = sub.dropna(subset=[metric])
        if p.empty:
            st.info(f"No {metric} readings.")
        else:
            # Hourly means keep the chart light over months of readings.
            p = (p.assign(hour=p["ts"].dt.floor("h").dt.tz_convert(LOCAL_TZ), sensor=p["name"].map(label))
                 .groupby(["sensor", "hour"], as_index=False)[metric].mean())
            st.plotly_chart(px.line(p, x="hour", y=metric, color="sensor", labels={"hour": ""}, height=550)
                            .update_layout(legend=dict(font=dict(size=10))), width="stretch")
        st.caption("Voltage is the better discharge signal: the battery % is derived from it and moves in coarse steps.")

    with tab_spot:
        st.caption("Compare two sensors that sat side by side. Sonoff quotes ±0.2 °C and ±2 % RH per sensor, so two "
                   "sensors can differ by up to about twice that. Well inside is not worth calibrating; well outside "
                   "means one is off or they were not in the same air.")
        c1, c2 = st.columns(2)
        a_name = c1.selectbox("Sensor a", names, format_func=label.get, key="spot_a")
        b_name = c2.selectbox("Sensor b", [n for n in names if n != a_name], format_func=label.get, key="spot_b")
        last = sub["ts_local"].max()
        c3, c4, c5, c6 = st.columns(4)
        d0 = c3.date_input("From", (last - pd.Timedelta(days=1)).date(), key="spot_d0")
        t0 = c4.time_input("at", dtime(0, 0), key="spot_t0")
        d1 = c5.date_input("To", last.date(), key="spot_d1")
        t1 = c6.time_input("at ", dtime(23, 59), key="spot_t1")
        c7, c8 = st.columns(2)
        spec_t = c7.number_input("Spec per sensor, ±°C", 0.0, 2.0, 0.2, 0.05)
        spec_rh = c8.number_input("Spec per sensor, ±% RH", 0.0, 10.0, 2.0, 0.5)
        check = [(a_name, b_name, str(datetime.combine(d0, t0)), str(datetime.combine(d1, t1)))]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            table, fig = densor_health.spot_check(df, check, tz=LOCAL_TZ, temp_unit=TEMP_UNIT,
                                                  spec_t_c=spec_t, spec_rh=spec_rh)
        st.dataframe(table, hide_index=True, width="stretch")
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
        msg = out.getvalue().replace("Sensors are named by their last four serial digits.", "").strip()
        if msg:
            st.caption(msg)
