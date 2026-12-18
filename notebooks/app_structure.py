"""Explorer page: structure in unlabeled temperature and humidity (the structure notebook).

Same methods as notebooks/structure.py, through densor_structure, with the window, site and thresholds as widgets.
The notebook keeps the written findings for its window; this page recomputes on whatever the widgets select. As in
the notebook, the baseline sensors stay anonymous (s01, s02, ...) until "Reveal sensor identities" is ticked.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import densor_structure as ds
from app_common import LOCAL_TZ, load
from densor_structure import FEATURES

REF_SUFFIX = "285999"  # the notebook's heating reference (primary bedroom northwest corner), when present


# ---------------------------------------------------------------- cached computations (keyed on the load time)

def _readings():
    return load()[1]


@st.cache_data(show_spinner="Gridding both sites…", max_entries=4)
def baseline(loaded_at, start, min_coverage):
    everything = _readings()
    w0 = pd.Timestamp(start, tz="UTC")
    w1 = everything.groupby("site")["ts"].max().min().floor("h")  # the last hour every site has reached
    idx5 = pd.date_range(w0, w1, freq="5min", inclusive="left")
    pool = everything[(everything["ts"] >= w0) & (everything["ts"] < w1)].dropna(subset=["temperature"])
    BT, BH = ds.fresh_grid(pool, "temperature", idx5), ds.fresh_grid(pool, "humidity", idx5)
    coverage = BT.notna().mean()
    names = coverage.index[coverage >= min_coverage]
    BT, BH = BT[names], BH.reindex(columns=names)
    anon = {n: f"s{i:02d}" for i, n in enumerate(np.random.default_rng(1).permutation(names), 1)}
    stats = ds.sensor_stats(BT, BH, LOCAL_TZ).rename(index=anon).sort_index()
    meta = pd.DataFrame({"name": list(anon), "id": list(anon.values())}).set_index("id")
    meta["site"] = meta["name"].str.split("-").str[1]
    meta["description"] = pool.groupby("name")["description"].max().reindex(meta["name"]).fillna("").to_numpy()
    meta["outdoor"] = meta["description"].str.lower().str.contains("outside")
    dropped = sorted(set(coverage.index) - set(names))
    return dict(w0=w0, w1=w1, BT=BT.rename(columns=anon), BH=BH.rename(columns=anon), stats=stats, meta=meta.sort_index(),
                dropped=dropped, pool_desc=pool.groupby("name")["description"].max().fillna(""))


@st.cache_data(show_spinner="Clustering…", max_entries=16)
def stats_clusters(loaded_at, start, min_coverage, members, max_k):
    b = baseline(loaded_at, start, min_coverage)
    X = b["stats"].loc[list(members), FEATURES]
    return ds.cluster(ds.euclid(X), X.index, max_k)


@st.cache_data(show_spinner="Correlating every pair of sensors…", max_entries=16)
def corr_clusters(loaded_at, start, min_coverage, members, max_k, detrend):
    b = baseline(loaded_at, start, min_coverage)
    S = b["BT"][list(members)]
    if detrend:
        S = S - S.rolling(36, center=True, min_periods=24).mean()
    R = ds.peak_lagged_corr(S)
    groups, labels, scores = ds.cluster(1 - R, S.columns, max_k)
    return R, groups, labels, scores


@st.cache_data(show_spinner="Gridding the site at 1 minute…", max_entries=4)
def site_grids(loaded_at, site, start, min_present):
    df = _readings()
    df = df[(df["site"] == site) & (df["ts"] >= pd.Timestamp(start, tz="UTC"))]
    desc = df.groupby("name")["description"].max()
    label = {n: (d or n[-6:]) for n, d in desc.items()}
    T, H = ds.grid(df, "temperature"), ds.grid(df, "humidity")
    keep = T.columns[T.notna().mean() > min_present]
    dropped = [label[c] for c in T.columns.difference(keep)]
    T, H = T[keep], H.reindex(columns=keep)
    outside = [c for c in T.columns if "outside" in label[c].lower()]
    return dict(T=T, H=H, label=label, dropped=dropped, outside=outside,
                indoor=[c for c in T.columns if c not in outside], cadence=ds.cadence(df, label))


@st.cache_data(show_spinner="Computing the coupling map (every pair, every lag)…", max_entries=4)
def coupling(loaded_at, site, start, min_present):
    g = site_grids(loaded_at, site, start, min_present)
    return ds.coupling(g["T"])


@st.cache_data(show_spinner="Fitting the density curve…", max_entries=4)
def density(loaded_at, site, start, min_present, draws):
    g = site_grids(loaded_at, site, start, min_present)
    C, _ = coupling(loaded_at, site, start, min_present)
    return ds.density_curve(g["T"], list(C.columns), g["label"], draws=draws)


@st.cache_data(show_spinner="Fitting residuals…", max_entries=4)
def anomalies(loaded_at, site, start, min_present):
    g = site_grids(loaded_at, site, start, min_present)
    rz_t, rz_h = ds.residual_z(g["T"][g["indoor"]]), ds.residual_z(g["H"][g["indoor"]])
    return ((rz_t.abs() > 4) | (rz_h.reindex_like(rz_t).abs() > 4)).sum(axis=1)


# ---------------------------------------------------------------- page

def silhouette_chart(scores, best, title):
    fig = px.bar(scores.rename_axis("k").reset_index(), x="k", y="silhouette", title=title, height=260)
    fig.update_traces(marker_color=["#c0392b" if k == best else "#7f8c8d" for k in scores.index])
    return fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))


def pick_k(labels, scores, key, label="Clusters (k)"):
    best = int(scores.idxmax())
    k = st.select_slider(label, options=list(scores.index), value=best, key=key,
                         help="Defaults to the k with the best silhouette")
    return pd.Series(labels[k], name="cluster"), k


def page_structure():
    st.subheader("Structure in unlabeled temperature and humidity")
    st.caption("Exploratory: find a pattern first, describe it, then propose what it might be, and only then check it "
               "against what is known about the sensors. Temperatures are in °C. The written findings for Nov 13 to "
               "Dec 7 are in notebooks/structure.py.")
    _, df, _, loaded_at = load()
    sites = sorted(df["site"].unique())
    first = df["ts_local"].min().date()

    with st.sidebar:
        st.subheader("Structure settings")
        start = str(st.date_input("Window start", pd.Timestamp("2026-11-13").date(), min_value=first,
                                  help="Both sites are used up to the last hour every site has uploaded"))
        min_coverage = st.slider("Baseline: keep sensors reporting at least", 0.1, 1.0, 0.5, 0.05,
                                 help="Share of the window a sensor must have reported in")
        max_k = st.slider("Most clusters to try", 3, 12, 9)
        reveal = st.toggle("Reveal sensor identities", False,
                           help="Match the anonymous ids to site and description, to check interpretations")
        site = st.selectbox("Site for sections 2-5", sites, index=sites.index("ch") if "ch" in sites else 0)
        min_present = st.slider("Sections 2-5: drop sensors missing more than", 0.0, 0.9, 0.2, 0.05,
                                help="Share of the window")
        min_present = 1 - min_present

    tabs = st.tabs(["1. Baseline", "2. Cadence", "3. Heating cycles", "4. Coupling map", "5. Events",
                    "6. Both houses, detrended"])
    b = baseline(loaded_at, start, min_coverage)
    stats, meta = b["stats"], b["meta"]

    # ---------------- 1
    with tabs[0]:
        st.caption(f"Window {b['w0']:%b %-d} to {b['w1']:%b %-d %H:%M} UTC, both sites pooled, on a 5-minute grid "
                   f"(sample-and-hold, blank after 30 min of silence). {len(stats)} sensors kept"
                   + (f"; {len(b['dropped'])} dropped for low coverage." if b["dropped"] else "."))
        shown = stats.join(meta[["site", "description"]]) if reveal else stats
        with st.expander("Per-sensor statistics", expanded=False):
            st.dataframe(shown.round(2), width="stretch")

        st.markdown("**1a. Per-sensor statistics, all sensors.** Average-linkage clustering on standardised "
                    "statistics; k chosen by silhouette (1 is perfectly separated, 0 no structure).")
        g_all_best, labels_all, scores_all = stats_clusters(loaded_at, start, min_coverage, tuple(stats.index), max_k)
        st.plotly_chart(silhouette_chart(scores_all, int(scores_all.idxmax()), "Silhouette by k, all sensors"),
                        width="stretch")
        g_all, _ = pick_k(labels_all, scores_all, "k_all")
        g_all.index = stats.index
        st.dataframe(ds.describe_clusters(g_all, stats), width="stretch")

        inner = tuple(g_all[g_all == g_all.value_counts().idxmax()].index)
        st.markdown(f"**1b. The largest cluster on its own** ({len(inner)} sensors), with its own standardisation.")
        g_in_best, labels_in, scores_in = stats_clusters(loaded_at, start, min_coverage, inner, max_k)
        st.plotly_chart(silhouette_chart(scores_in, int(scores_in.idxmax()), "Silhouette by k, largest cluster"),
                        width="stretch")
        g_in, _ = pick_k(labels_in, scores_in, "k_in")
        g_in.index = list(inner)
        st.dataframe(ds.describe_clusters(g_in, stats.loc[list(inner)]), width="stretch")
        sc = stats.loc[list(inner)].assign(cluster=g_in.astype(str)).reset_index(names="sensor")
        if reveal:
            sc = sc.merge(meta[["site", "description"]], left_on="sensor", right_index=True)
        st.plotly_chart(px.scatter(sc, x="mean_T", y="mean_AH", color="cluster",
                                   hover_data=["sensor"] + (["site", "description"] if reveal else []),
                                   title="Mean temperature and absolute humidity per sensor (largest cluster)"),
                        width="stretch")

        st.markdown("**1c. Raw correlation, the largest cluster.** Clustered on one minus the peak correlation of "
                    "raw temperature over lags of ±60 minutes: which sensors move together.")
        R_raw, _, labels_raw, scores_raw = corr_clusters(loaded_at, start, min_coverage, inner, max_k, False)
        st.plotly_chart(silhouette_chart(scores_raw, int(scores_raw.idxmax()), "Silhouette by k, raw correlation"),
                        width="stretch")
        g_raw, _ = pick_k(labels_raw, scores_raw, "k_raw")
        g_raw.index = list(inner)
        st.dataframe(pd.crosstab(g_raw.rename("raw correlation cluster"), g_in.rename("statistics cluster")),
                     width="stretch")

        st.markdown("**Checking the interpretations**")
        if not reveal:
            st.info("Tick \"Reveal sensor identities\" in the sidebar to match the anonymous ids to sites and "
                    "descriptions.")
        else:
            m_in = meta.loc[list(inner)]
            c1, c2, c3 = st.columns(3)
            c1.markdown("1a, all sensors")
            c1.dataframe(pd.crosstab(g_all, [meta.loc[g_all.index, "site"],
                                             meta.loc[g_all.index, "outdoor"].map({True: "outdoor", False: "indoor"})]))
            c2.markdown("1b, statistics clusters")
            c2.dataframe(pd.crosstab(g_in, m_in["site"]))
            c3.markdown("1c, raw correlation clusters")
            c3.dataframe(pd.crosstab(g_raw, m_in["site"]))
            members = pd.DataFrame({"sensor": list(inner), "statistics cluster": g_in.values,
                                    "raw correlation cluster": g_raw.values, "site": m_in["site"].values,
                                    "description": m_in["description"].values})
            st.dataframe(members.sort_values(["statistics cluster", "site", "description"]), hide_index=True,
                         width="stretch")
            is_sr = (m_in["site"] == m_in["site"].mode()[0]).to_numpy()
            acc = {}
            for col in ["mean_AH", "mean_T", "mean_RH"]:
                v = stats.loc[list(inner), col].to_numpy()
                acc[col] = max(max(((v > t) == is_sr).mean(), ((v <= t) == is_sr).mean()) for t in v)
            st.caption("How well one statistic alone sorts the largest cluster by site (best single threshold): "
                       + ", ".join(f"{c} {a:.0%}" for c, a in acc.items()))

            pool_desc = b["pool_desc"]
            outdoor = [n for n in pool_desc.index if "outside" in pool_desc[n].lower()]
            if len(outdoor) >= 2:
                st.markdown("**Outdoor sensors compared**, only at times when both had reported recently")
                ev = _readings()
                pool = ev[(ev["ts"] >= b["w0"]) & (ev["ts"] < b["w1"])].dropna(subset=["temperature"])
                idx5 = b["BT"].index
                OT = ds.fresh_grid(pool, "temperature", idx5)[outdoor]
                OH = ds.fresh_grid(pool, "humidity", idx5)[outdoor]
                ok = OT.notna().all(axis=1).to_numpy()
                hour = idx5.tz_convert(LOCAL_TZ).hour
                night = ok & ((hour >= 22) | (hour < 6))
                st.dataframe(pd.DataFrame({pool_desc[n]: {
                    "share of window reporting": OT[n].notna().mean(), "mean °C": OT[n][ok].mean(),
                    "mean °C at night (22-06)": OT[n][night].mean(),
                    "abs humidity g/m³": ds.absolute_humidity(OT[n], OH[n])[ok].mean()} for n in outdoor}).round(2),
                    width="stretch")
                lagcorr = pd.Series({5 * k: OT[outdoor[0]].corr(OT[outdoor[1]].shift(k)) for k in range(-24, 25, 3)})
                st.caption(f"Both outdoor sensors reporting {ok.mean():.0%} of the window. Best correlation "
                           f"r={lagcorr.max():.2f} at {lagcorr.idxmax():+d} min lag.")

    g = site_grids(loaded_at, site, start, min_present)
    T, H, label, indoor = g["T"], g["H"], g["label"], g["indoor"]
    if g["dropped"]:
        note = f"{site}: dropped as mostly missing: " + "; ".join(g["dropped"]) + "."
    else:
        note = f"{site}: no sensors dropped."

    # ---------------- 2
    with tabs[1]:
        st.caption("Sensors report on a change above a threshold plus a heartbeat, so the right way onto a common "
                   "grid is sample-and-hold, masked after 30 min of silence. Median gap: how quickly a slow change is "
                   "seen; longest gap: the heartbeat; smallest step: resolution. A transient smaller than a step or "
                   "shorter than a report is invisible.")
        st.dataframe(g["cadence"], hide_index=True, width="stretch")

    # ---------------- 3
    with tabs[2]:
        st.caption(note)
        days = st.slider("Days shown", 1, 7, 2)
        end = T.index.max()
        w = T.loc[end - pd.Timedelta(days=days):end, indoor]
        w = (w - w.mean()).tz_convert(LOCAL_TZ)
        long = w.rename(columns=label).melt(ignore_index=False, var_name="sensor", value_name="dT").reset_index(names="time")
        with st.expander(f"Last {days} days, each sensor minus its mean (sawtooth = coupled to the heating)"):
            st.plotly_chart(px.line(long, x="time", y="dT", facet_row="sensor", height=60 * len(indoor))
                            .update_yaxes(title_text="", matches=None)
                            .for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], textangle=0, x=0,
                                                                    xanchor="right"))
                            .update_layout(margin=dict(l=260)), width="stretch")
        default_ref = next((c for c in indoor if c.endswith(REF_SUFFIX)), None) or ds.sharpest_sawtooth(T, indoor)
        c1, c2 = st.columns(2)
        ref = c1.selectbox("Reference sensor for onsets", indoor, index=indoor.index(default_ref), format_func=label.get,
                           help="The sensor with the sharpest sawtooth works best")
        rise = c2.slider("Onset: rise of at least (°C within 10 min)", 0.1, 1.0, 0.3, 0.05)
        on = ds.onsets(T[ref], rise=rise)
        if len(on) < 2:
            st.warning("Fewer than two onsets found; try another reference or a smaller rise.")
        else:
            interval = pd.Series(on).diff().dt.total_seconds().div(60)
            st.caption(f"{len(on)} heating onsets; median interval {interval.median():.0f} min (quartiles "
                       f"{interval.quantile(.25):.0f}-{interval.quantile(.75):.0f}). Each sensor's change from its value "
                       "at each onset, averaged over all onsets: amplitude and lag (time to half the peak) per space. "
                       "The outdoor sensor is a control.")
            eta, resp = ds.event_triggered(T, on, label)
            order = resp["sensor"].tolist()
            st.plotly_chart(px.imshow(eta.rename(columns=label)[order].T, aspect="auto", color_continuous_scale="RdBu_r",
                                      color_continuous_midpoint=0,
                                      labels=dict(x="minutes after heating onset", y="", color="°C"),
                                      title="Average response to a heating cycle, by sensor").update_layout(height=650),
                            width="stretch")
            st.dataframe(resp.round(2), hide_index=True, width="stretch")

    # ---------------- 4
    with tabs[3]:
        st.caption(note + " Each signal minus its 3-hour centred mean leaves the short-term dynamics (heating, doors, "
                   "sun). For each pair, the highest correlation over lags of ±60 minutes, and the lag. Positive lag: "
                   "the column sensor follows the row sensor.")
        C, LAG = coupling(loaded_at, site, start, min_present)
        threshold = st.slider("Zone threshold (correlation)", 0.3, 0.9, 0.6, 0.05)
        groups = ds.zones(C, label, threshold)
        for k, grp in enumerate(groups, 1):
            st.markdown(f"- zone {k}: " + "; ".join(label[n] for n in grp))
        seq = [n for grp in groups for n in grp]
        st.plotly_chart(px.imshow(C.loc[seq, seq].rename(index=label, columns=label), zmin=0, zmax=1,
                                  color_continuous_scale="Viridis",
                                  title="Peak lagged correlation of fast signals (ordered by zone)")
                        .update_layout(height=750), width="stretch")
        with st.expander("Each sensor's three strongest partners"):
            st.dataframe(pd.DataFrame([{"sensor": label[a], **{
                f"partner {k + 1}": f"{label[b_]} (r={C.loc[a, b_]:.2f}, {LAG.loc[a, b_]:+.0f} min)"
                for k, b_ in enumerate(C.loc[a].drop(a).nlargest(3).index)}} for a in seq]), hide_index=True,
                width="stretch")

        st.markdown("**Density curve.** For each target, a ridge regression of its signal on k random other sensors "
                    "(fit on the first half, scored on the second). The fast signal measures what density adds; raw "
                    "temperature is easy to predict from a few sensors because everything follows the weather.")
        draws = st.select_slider("Random draws per k", [1, 3, 5, 10], value=10)
        if st.toggle("Compute the density curve", key="density_on", help="Takes a while the first time"):
            scores = density(loaded_at, site, start, min_present, draws)
            curve = scores.groupby(["signal", "k"])["r2"].median().reset_index()
            st.plotly_chart(px.line(curve, x="k", y="r2", color="signal", markers=True,
                                    title="Median out-of-sample R² vs number of other sensors",
                                    labels={"k": "other sensors used", "r2": "median R²"}).update_yaxes(range=[-0.1, 1]),
                            width="stretch")
            st.dataframe(scores[scores["signal"] == "fast"].groupby(["target", "k"])["r2"].median().unstack().round(2),
                         width="stretch")

    # ---------------- 5
    with tabs[4]:
        st.caption(note)
        st.markdown("**Coincident rises in a group of sensors.** Times when several sensors in the group rose at "
                    "once, such as room air entering a closet when its door opens.")
        c1, c2, c3, c4 = st.columns(4)
        text = c1.text_input("Group: descriptions containing", "bedroom closet")
        d_temp = c2.number_input("Rise ≥ °C", 0.1, 3.0, 0.3, 0.1)
        d_rh = c3.number_input("or ≥ % RH", 0.5, 20.0, 2.0, 0.5)
        min_sensors = c4.number_input("in at least this many sensors", 1, 20, 3)
        group = [c for c in T.columns if text.lower() in label[c].lower()]
        st.caption(f"{len(group)} sensors in the group: " + "; ".join(label[c] for c in group))
        starts = pd.DatetimeIndex([])
        if group:
            starts, moving, d_t, d_h = ds.coincident_rises(T, H, group, d_temp, d_rh, min_sensors=min_sensors)
            st.dataframe(ds.episodes_table(starts, moving, d_t, d_h, LOCAL_TZ), hide_index=True, width="stretch")

        st.markdown("**Look at a window.** Solid lines RH, dotted lines change in temperature from the start; the "
                    "eight sensors that moved most are shown.")
        choices = [t.tz_convert(LOCAL_TZ) for t in starts]
        c1, c2, c3, c4 = st.columns(4)
        pick = c1.selectbox("Episode", ["(pick a time)"] + [f"{t:%a %b %d %H:%M}" for t in choices],
                            index=len(choices) if choices else 0)
        if pick == "(pick a time)":
            d = c2.date_input("Date", T.index.max().tz_convert(LOCAL_TZ).date(), key="ev_d")
            t = c3.time_input("Time", pd.Timestamp("12:00").time(), key="ev_t")
            t0 = pd.Timestamp.combine(d, t).tz_localize(LOCAL_TZ)
        else:
            t0 = choices[[f"{t:%a %b %d %H:%M}" for t in choices].index(pick)]
        span = c4.select_slider("Minutes before / after", ["30 / 60", "60 / 120", "60 / 180", "120 / 360"],
                                value="60 / 120")
        span = [int(v) for v in span.split(" / ")]
        only_group = st.checkbox("Only the group's sensors", bool(group) and pick != "(pick a time)")
        cols = group if only_group and group else list(T.columns)
        s, e = t0 - pd.Timedelta(minutes=span[0]), t0 + pd.Timedelta(minutes=span[1])
        t_, h_ = T.tz_convert(LOCAL_TZ).loc[s:e, cols], H.tz_convert(LOCAL_TZ).loc[s:e, cols]
        if t_.empty:
            st.info("No readings in that window.")
        else:
            moved = (h_.max() - h_.min() + (t_.max() - t_.min()) * 3).nlargest(8).index
            fig = go.Figure()
            for c in moved:
                fig.add_scatter(x=h_.index, y=h_[c], name=f"{label[c]} (RH)", line_shape="hv")
            for c in moved:
                fig.add_scatter(x=t_.index, y=t_[c] - t_[c].iloc[0], name=f"{label[c]} (ΔT)", line_shape="hv",
                                yaxis="y2", line_dash="dot")
            fig.update_layout(height=550, yaxis_title="RH (%)", legend=dict(font=dict(size=9)),
                              yaxis2=dict(title="ΔT (°C)", overlaying="y", side="right"))
            st.plotly_chart(fig, width="stretch")

        st.markdown("**House-wide anomaly timeline.** Each sensor's fast signal predicted from all the others; a "
                    "residual over 4σ means it did something the rest didn't explain. Counted per 6 hours against "
                    "the reference sensor's mean temperature (a setpoint proxy).")
        flagged = anomalies(loaded_at, site, start, min_present)
        daily = flagged.tz_convert(LOCAL_TZ).resample("6h").sum()
        ref_c = next((c for c in indoor if c.endswith(REF_SUFFIX)), None) or ds.sharpest_sawtooth(T, indoor)
        setpoint = T[ref_c].tz_convert(LOCAL_TZ).resample("6h").mean()
        fig = go.Figure()
        fig.add_bar(x=daily.index, y=daily.values, name="anomalous sensor-steps per 6 h")
        fig.add_scatter(x=setpoint.index, y=setpoint.values, name=f"{label[ref_c]} mean °C", yaxis="y2")
        fig.update_layout(height=450, yaxis2=dict(title="°C", overlaying="y", side="right"))
        st.plotly_chart(fig, width="stretch")

    # ---------------- 6
    with tabs[5]:
        st.caption("The baseline's correlation clustering repeated on the 3-hour high-passed temperature (the fast "
                   "signal of sections 4 and 5), for the same sensors as 1b-1c, still anonymous.")
        R_fast, _, labels_fast, scores_fast = corr_clusters(loaded_at, start, min_coverage, inner, max_k, True)
        st.plotly_chart(silhouette_chart(scores_fast, int(scores_fast.idxmax()), "Silhouette by k, fast signal"),
                        width="stretch")
        g_fast, _ = pick_k(labels_fast, scores_fast, "k_fast")
        g_fast.index = list(inner)
        st.dataframe(ds.describe_clusters(g_fast, stats.loc[list(inner)]), width="stretch")
        if not reveal:
            st.info("Tick \"Reveal sensor identities\" to check the clusters against sites and descriptions.")
        else:
            m_in = meta.loc[list(inner)]
            st.dataframe(pd.crosstab(g_fast, m_in["site"]), width="stretch")
            st.dataframe(pd.DataFrame({"sensor": list(inner), "cluster": g_fast.values, "site": m_in["site"].values,
                                       "description": m_in["description"].values}).sort_values(["cluster", "site"]),
                         hide_index=True, width="stretch")
            site_of = m_in["site"].to_numpy()
            same = (site_of[:, None] == site_of[None, :]) & ~np.eye(len(site_of), dtype=bool)
            st.caption(f"Mean peak correlation of the fast signal: same house {R_fast[same].mean():.2f}, different "
                       f"houses {R_fast[site_of[:, None] != site_of[None, :]].mean():.2f}.")
            order = np.argsort([f"{s}{i}" for s, i in zip(site_of, inner)])
            names = [f"{site_of[i]}: {m_in['description'].iloc[i][:30]} ({inner[i]})" for i in order]
            st.plotly_chart(px.imshow(R_fast[np.ix_(order, order)], x=names, y=names, zmin=0, zmax=1,
                                      color_continuous_scale="Viridis",
                                      title="Peak lagged correlation of fast temperature, ordered by site")
                            .update_layout(height=900), width="stretch")
