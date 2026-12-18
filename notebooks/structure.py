# %% [markdown]
# # Densor: structure in unlabeled temperature and humidity
#
# Can a dense grid of plain temperature and humidity sensors show more than "it was X degrees here", with no other
# sensor types and no labels? The approach throughout is exploratory: find a pattern first, describe it, then propose
# what it might be and only afterwards check that against what is known about the sensors (where they are, what
# happened).
#
# 1. **Baseline: the raw data, both houses pooled.** Simple per-sensor statistics and raw correlations, clustered with
#    the number of clusters chosen from the data. What groups appear, and what are they?
# 2. **Reporting cadence**: what the sensors can and can't see.
# 3. **Heating cycles** (one house, `SITE`): each space's response to the heating, which the baseline can't see.
# 4. **A coupling map learned from the data**: thermal zones from lagged correlations of the detrended signal, and a
#    density curve of how much each sensor's short-term behaviour the others explain as sensors are added.
# 5. **Events**: coincident deviations across sensors, such as a closet door opening, a humidity surge spreading
#    through the basement, and the house being occupied.
# 6. **Both houses again, detrended**: the baseline correlation clustering repeated on the detrended signal.
#
# Temperatures here are in °C (the stored unit), since this is analysis rather than display.

# %%
# %load_ext autoreload
# %autoreload 2

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import densor_data as dd
import densor_structure as ds  # the analysis functions, shared with the explorer app's Structure page
from densor_structure import FEATURES, STALE, absolute_humidity, describe_clusters, euclid, peak_lagged_corr  # noqa: F401

LOCAL_TZ = dd.LOCAL_TZ
SITE = "ch"
START = "2026-11-13"  # most ch sensors were placed by Nov 12
con, roots = dd.connect()

# %%
everything = dd.load_readings(con, roots)  # both sites
df = everything[(everything["site"] == SITE) & (everything["ts"] >= pd.Timestamp(START, tz="UTC"))]
desc = df.groupby("name")["description"].max()
label = {n: (d or n[-6:]) for n, d in desc.items()}  # short labels for plots
pd.set_option("display.max_colwidth", None)
df.groupby("name").agg(description=("description", "max"), rows=("ts", "size"), last=("ts_local", "max"))

# %% [markdown]
# ## 1. Baseline: the raw data, both houses pooled
#
# Every sensor from both sites, from Nov 13 to the last hour both sites have uploaded. (sr's Pi lost its network from
# Dec 1 to 6, but it kept logging and uploaded those days once it was back; its clock looks right, since sr's daily
# temperature pattern for Dec 1 to 6 lines up with November's to within about 10 minutes. The one real gap, about
# 1.5 hours on the evening of Dec 6 while sr's Zigbee dongle was unplugged, is blanked by the staleness rule below.)
# Each sensor is put on a 5-minute grid by sample-and-hold, blank where it had not reported for more than `STALE`, and kept if it was
# reporting for at least half the window. Sensors are referred to by an anonymous id (`s01`, ...) until the end of the
# section; site, location and descriptions are left out of the analysis and used only to check interpretations.

# %%
W0 = pd.Timestamp("2026-11-13", tz="UTC")
W1 = everything.groupby("site")["ts"].max().min().floor("h")  # the last hour every site has reached
print(f"window: {W0:%b %d} to {W1:%b %d %H:%M} UTC")
idx5 = pd.date_range(W0, W1, freq="5min", inclusive="left")
pool = everything[(everything["ts"] >= W0) & (everything["ts"] < W1)].dropna(subset=["temperature"])


fresh_grid = ds.fresh_grid

BT, BH = fresh_grid(pool, "temperature", idx5), fresh_grid(pool, "humidity", idx5)
coverage = BT.notna().mean()
names = coverage.index[coverage >= 0.5]
BT, BH = BT[names], BH.reindex(columns=names)
anon = {n: f"s{i:02d}" for i, n in enumerate(np.random.default_rng(1).permutation(names), 1)}  # hide site in the id
stats = ds.sensor_stats(BT, BH, LOCAL_TZ).rename(index=anon).sort_index()
stats.round(2)

# %% [markdown]
# Clustering: average-linkage agglomerative clustering, and the number of clusters chosen by the silhouette score
# (how much closer each sensor is to its own cluster than to the nearest other one; 1 is perfectly separated, 0 is no
# structure). For the statistics the distance is Euclidean on standardised features; for time series it is one minus the
# peak correlation over lags of ±60 minutes.

# %%
def explore(D, index, max_k=9):
    """Silhouette for each k, and the labels at the best k."""
    groups, labels, scores = ds.cluster(D, index, max_k)
    print("silhouette by number of clusters:", scores.round(2).to_dict(), "-> k =", int(scores.idxmax()))
    return groups, labels


def describe(groups, X=stats):
    """Each cluster's size and mean statistics."""
    return describe_clusters(groups, X)

# %% [markdown]
# ### 1a. Per-sensor statistics, all sensors

# %%
g_all, labels_all = explore(euclid(stats[FEATURES]), stats.index)
describe(g_all)

# %% [markdown]
# The clearest structure is a split into a large group and a single sensor. It has a mean temperature around 3 °C,
# swings of about 8.5 °C a day and RH near 67 %, against 7 to 23 °C and 0.5 to 3 °C swings for the rest.
# **Hypothesis: it is outdoors.** (Checked at the end of the section.)
#
# ### 1b. The large group on its own
#
# Repeating the clustering within the large group, with its own standardisation:

# %%
inner = g_all[g_all == g_all.value_counts().idxmax()].index
g_in, labels_in = explore(euclid(stats.loc[inner, FEATURES]), inner)
describe(g_in, stats.loc[inner])

# %% [markdown]
# Two large clusters dominate, and what separates them is mostly absolute humidity (about 5.2 against 7.3 g/m³) and
# mean temperature (about 13 against 19 °C), with nearly the same relative humidity. Every sensor in one has less water
# vapour in its air than every sensor in the other. Air mixes within a building far faster than between buildings, so
# **hypothesis: the two large clusters are two separate buildings**, and the smaller ones are spots inside them with
# a local heat or moisture source, or very cold ones. The scatter shows the gap.

# %%
px.scatter(stats.loc[inner].assign(cluster=g_in.astype(str)).reset_index(names="sensor"), x="mean_T", y="mean_AH",
           color="cluster", hover_data=["sensor"],
           title="Mean temperature and absolute humidity per sensor (large group only)").show()

# %% [markdown]
# ### 1c. Raw correlation, the large group
#
# The statistics ignore timing. Clustering the same sensors on the peak lagged correlation of their raw temperature
# series asks which sensors move together:

# %%
R_raw = peak_lagged_corr(BT.rename(columns=anon)[inner])
g_raw, labels_raw = explore(1 - R_raw, inner)
pd.crosstab(g_raw.rename("raw correlation cluster"), g_in.rename("statistics cluster"))

# %% [markdown]
# The silhouette is nearly flat from k=2 to 9 (0.53 to 0.56), so there is no single natural number of groups; the
# best is five. None of the five straddles the statistics' two large clusters: two draw only on one side (with its cold
# and warm small clusters) and three only on the other. Correlation ignores level, and raw temperature everywhere
# carries the same slow weather and daily swings, so what divides sensors here is which heat source they follow most.
# **Hypothesis: one building has three parts that warm and cool on different schedules; the other is mostly one,
# with a small group near its heat source.**
#
# ### Checking the interpretations
#
# Only now are the anonymous ids matched to the metadata.

# %%
meta = pd.DataFrame({"name": list(anon), "id": list(anon.values())}).set_index("id")
meta["site"] = meta["name"].str.split("-").str[1]
meta["description"] = pool.groupby("name")["description"].max().reindex(meta["name"]).fillna("").to_numpy()
meta["outdoor"] = meta["description"].str.lower().str.contains("outside")
print("1a, all sensors:")
print(pd.crosstab(g_all, [meta.loc[g_all.index, "site"], meta.loc[g_all.index, "outdoor"].map({True: "outdoor", False: "indoor"})]))
print("\n1b, statistics clusters of the large group:")
print(pd.crosstab(g_in, meta.loc[inner, "site"]))
for c, n in g_in.value_counts().items():
    if n <= 5:
        print(f"  cluster {c}:", list(meta.loc[g_in[g_in == c].index, "description"]))
print("\n1c, raw correlation clusters of the large group:")
print(pd.crosstab(g_raw, meta.loc[inner, "site"]))
for c, n in g_raw.value_counts().items():
    if n <= 10:
        print(f"  cluster {c}:", list(meta.loc[g_raw[g_raw == c].index, "description"]))

# %%
# How well one statistic on its own sorts the large group into the two houses (best single threshold).
is_sr = (meta.loc[inner, "site"] == "sr").to_numpy()
for col in ["mean_AH", "mean_T", "mean_RH"]:
    v = stats.loc[inner, col].to_numpy()
    acc = max(max(((v > t) == is_sr).mean(), ((v <= t) == is_sr).mean()) for t in v)
    print(f"{col}: {acc:.0%} of indoor sensors on the right side of the best threshold")

# %% [markdown]
# - The single sensor in 1a is ch's outdoor sensor. sr's outdoor sensor reported for less than half the window (it
#   was barely heard from Nov 27 to Dec 4), so it falls below the coverage cut and isn't in the baseline.
# - The two large clusters in 1b are the two houses, ch and sr, with no exceptions. The small clusters are three warm ch
#   spots (kitchen fridge, basement boiler room, primary bedroom corner), three cold ch closet and loft floors, two sr
#   office sensors that run warm and swing a lot (near heat or sun), and a cooler, more humid sr group (basement,
#   kitchen plants, a north window).
# - Mean absolute humidity alone puts every indoor sensor in the right house; mean temperature does not quite (90 %).
# - In 1c every raw-correlation cluster is from one house. The three sr groups are the office and guest room; the
#   kitchen, bathroom and basement; and the living room, entry and the sensor on top of the minisplit. The small ch
#   group is the basement ceiling, the boiler room and the primary bedroom corner, which has ch's largest heating swings
#   (section 3).
# - **This changed with the longer window.** Over Nov 13 to 30 only, raw correlation found two groups, one holding all
#   of ch plus eight sr sensors (basement, kitchen, bathroom, entry, one guest room spot). With the extra week those
#   sensors separate from ch. So raw correlation mixing the houses was a
#   property of that window, not a stable finding; level (absolute humidity) is the robust separator.
#
# Is the humidity difference the climate (the houses are a couple of hundred miles apart, sr further north and
# higher)? The outdoor sensors, compared only at times when both had reported recently:

# %%
pool_desc = pool.groupby("name")["description"].max().fillna("")
outdoor_names = list(pool_desc.index[pool_desc.str.lower().str.contains("outside")])
OT, OH = fresh_grid(pool, "temperature", idx5)[outdoor_names], fresh_grid(pool, "humidity", idx5)[outdoor_names]
print("share of the window each outdoor sensor was reporting:", OT.notna().mean().rename(pool_desc).round(2).to_dict())
ok = OT.notna().all(axis=1).to_numpy()
hour = idx5.tz_convert(LOCAL_TZ).hour
night = ok & ((hour >= 22) | (hour < 6))
print(f"both outdoor sensors reporting {ok.mean():.0%} of the window")
print(pd.DataFrame({pool_desc[n]: {"mean °C": OT[n][ok].mean(), "mean °C at night (22-06)": OT[n][night].mean(),
                                   "abs humidity g/m³": absolute_humidity(OT[n], OH[n])[ok].mean()}
                    for n in outdoor_names}).round(2))
lagcorr = pd.Series({5 * k: OT[outdoor_names[0]].corr(OT[outdoor_names[1]].shift(k)) for k in range(-24, 25, 3)})
print(f"outdoor sensors' best correlation r={lagcorr.max():.2f} at {lagcorr.idxmax():+d} min lag")

# %% [markdown]
# At night the sr outdoor sensor reads about 0.9 °C warmer than ch's, and more by day, which may be sun on it or its
# spot by the house rather than the air. Outdoor absolute humidity differs by about 1.1 g/m³, half the indoor gap
# (about 2.2 g/m³). So the indoor differences between the houses come mostly from how each is run (heating setpoint,
# occupancy and its moisture) rather than from climate. The sr outdoor sensor reported only about half the time, so
# this comparison is weak. The outdoor sensors' best match is at a lag of about half an hour, which could be weather
# moving between the sites or sun reaching the sensors at different times, so it doesn't test the sites' clocks.
#
# **What the baseline can't see.** It sorts sensors by level and by broad co-movement: outdoors versus indoors, which
# building, and a few unusual spots. It says nothing about how the spaces inside one building respond to the heating,
# how they are connected, or when something happened. The rest of the notebook looks at that, starting with one house.

# %% [markdown]
# ## 2. Reporting cadence
#
# The SNZB-02 sensors report when a value changes by more than a threshold, plus a periodic heartbeat. Between reports
# the true value is within the threshold of the last report, so the right way to put them on a common time grid is
# sample-and-hold (forward fill), not interpolation. A sensor that has been silent longer than `STALE` has dropped
# off and is masked instead.
#
# What to look for: the median gap (how quickly a slow change is seen), the longest gap (the heartbeat) and the
# smallest step (resolution). A transient smaller than one step, or shorter than a report, is invisible.

# %%
ds.cadence(df, label)


# %%
def grid(col, freq="1min"):
    """One column per sensor on a regular UTC grid: sample-and-hold, masked where the sensor had gone silent."""
    return ds.grid(df, col, freq)


T = grid("temperature")
H = grid("humidity")
# Drop sensors that are missing for more than a fifth of the period (dead battery, moved, not yet placed).
keep = T.columns[T.notna().mean() > 0.8]
print("dropped (mostly missing):", [label[c] for c in T.columns.difference(keep)])
T, H = T[keep], H.reindex(columns=keep)
outside = [c for c in T.columns if "outside" in label[c].lower()]
indoor = [c for c in T.columns if c not in outside]

# %% [markdown]
# ## 3. Heating cycles (one house)
#
# Two days of every indoor sensor, each minus its own mean, so the shapes line up. Sawtooth sensors are coupled to the
# heating system; smooth slow ones are not.

# %%
end = T.index.max()
w = T.loc[end - pd.Timedelta("2D"):end, indoor]
w = (w - w.mean()).tz_convert(LOCAL_TZ)
long = w.rename(columns=label).melt(ignore_index=False, var_name="sensor", value_name="dT").reset_index(names="time")
px.line(long, x="time", y="dT", facet_row="sensor", height=60 * len(indoor),
        title="Last two days, each sensor minus its mean (°C)").update_yaxes(title_text="", matches=None) \
  .for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], textangle=0, x=0, xanchor="right")) \
  .update_layout(margin=dict(l=260)).show()

# %% [markdown]
# **Heating onsets** are detected without labels from the sensor with the sharpest sawtooth (`REF`): a rise of at
# least 0.3 °C within 10 minutes, at least an hour after the previous one. Then an **event-triggered average**: for
# every onset, each sensor's change from its value at the onset, averaged over all onsets. That gives each space's
# response amplitude, and its lag (time to half of the peak). The outdoor sensor is a control: its small "response"
# is coincidence with the time of day, not heating.

# %%
REF = next(c for c in indoor if c.endswith("285999"))  # primary bedroom northwest corner


onsets = ds.onsets

on = onsets(T[REF])
interval = pd.Series(on).diff().dt.total_seconds().div(60)
print(f"{len(on)} heating onsets; median interval {interval.median():.0f} min "
      f"(quartiles {interval.quantile(.25):.0f}-{interval.quantile(.75):.0f})")

eta, resp = ds.event_triggered(T, on, label)
resp.round(2)

# %%
order = resp["sensor"].tolist()
px.imshow(eta.rename(columns=label)[order].T, aspect="auto", color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
          labels=dict(x="minutes after heating onset", y="", color="°C"),
          title="Average response to a heating cycle, by sensor").update_layout(height=650).show()

# %% [markdown]
# ## 4. Coupling map learned from the data
#
# Remove the slow part of each signal (a 3-hour centred rolling mean), so what is left is the short-term dynamics:
# heating cycles, door openings, sun. Then for each pair of sensors, take the highest correlation over lags of ±60
# minutes, and the lag where it occurs. Positive lag: the column sensor follows the row sensor.

# %%
C, LAG = ds.coupling(T)
cols = list(C.columns)


def zones(C, threshold=0.6):
    """Connected groups of sensors whose fast signals correlate above `threshold`."""
    return ds.zones(C, label, threshold)


groups = zones(C)
for k, g in enumerate(groups, 1):
    print(f"zone {k}: " + "; ".join(label[n] for n in g))
seq = [n for g in groups for n in g]
px.imshow(C.loc[seq, seq].rename(index=label, columns=label), zmin=0, zmax=1, color_continuous_scale="Viridis",
          title="Peak lagged correlation of fast signals (ordered by zone)").update_layout(height=750).show()

# %%
# Each sensor's three strongest partners, with the lag.
pd.DataFrame([{"sensor": label[a],
               **{f"partner {k + 1}": f"{label[b]} (r={C.loc[a, b]:.2f}, {LAG.loc[a, b]:+.0f} min)"
                  for k, b in enumerate(C.loc[a].drop(a).nlargest(3).index)}} for a in seq])

# %% [markdown]
# ### Density curve
#
# The capstone's question in miniature. For each target sensor, fit a ridge regression of its fast signal on `k`
# other sensors chosen at random (fit on the first half of the period, scored on the second half), for growing `k`.
# The median out-of-sample R² across targets and draws shows how much of a space's short-term behaviour the rest of
# the grid explains as sensors are added. The raw (unfiltered) temperature is shown for comparison: it is easy to
# predict from a few sensors because everything follows the weather and the thermostat, so it is the fast signal
# that measures what density adds.


# %%
scores = ds.density_curve(T, cols, label)
curve = scores.groupby(["signal", "k"])["r2"].median().reset_index()
px.line(curve, x="k", y="r2", color="signal", markers=True, title="Median out-of-sample R² vs number of other sensors",
        labels={"k": "other sensors used", "r2": "median R²"}).update_yaxes(range=[-0.1, 1]).show()

# %%
# Per target, for the fast signal. Sensors in zones of their own stay near zero however many others are added:
# nothing else in the grid sees what they see.
scores[scores["signal"] == "fast"].groupby(["target", "k"])["r2"].median().unstack().round(2)

# %% [markdown]
# ## 5. Events
#
# ### Closet door signature
#
# The bedroom closet sensors form their own zone: they don't follow the heating cycles, so anything that moves several
# of them at once is an event in the closet. Below are times when at least three of them rose by ≥0.3 °C or ≥2 % RH
# within 10 minutes. Warm, humid room air entering all at once is what a door opening looks like.

# %%
closet = [c for c in T.columns if "bedroom closet" in label[c].lower()]
starts, moving, d_t, d_h = ds.coincident_rises(T, H, closet)
ds.episodes_table(starts, moving, d_t, d_h, LOCAL_TZ)


# %%
def show_window(t0, minutes_before=60, minutes_after=120, cols=None, title=""):
    t0 = pd.Timestamp(t0)
    t0 = t0.tz_localize(LOCAL_TZ) if t0.tzinfo is None else t0
    s, e = t0 - pd.Timedelta(minutes=minutes_before), t0 + pd.Timedelta(minutes=minutes_after)
    cols = cols or list(T.columns)
    t, h = T.tz_convert(LOCAL_TZ).loc[s:e, cols], H.tz_convert(LOCAL_TZ).loc[s:e, cols]
    moved = (h.max() - h.min() + (t.max() - t.min()) * 3).nlargest(8).index
    fig = go.Figure()
    for c in moved:
        fig.add_scatter(x=h.index, y=h[c], name=f"{label[c]} (RH)", line_shape="hv")
    for c in moved:
        fig.add_scatter(x=t.index, y=t[c] - t[c].iloc[0], name=f"{label[c]} (ΔT)", line_shape="hv", yaxis="y2",
                        line_dash="dot")
    fig.update_layout(title=title, height=550, yaxis_title="RH (%)",
                      yaxis2=dict(title="ΔT (°C)", overlaying="y", side="right"), legend=dict(font=dict(size=9)))
    return fig


if len(starts):
    show_window(starts[-1].tz_convert(LOCAL_TZ), cols=closet,
                title="Closet sensors around the most recent closet event (solid RH, dotted ΔT)").show()

# %% [markdown]
# ### A humidity surge spreading through the basement
#
# On the evening of Sunday Nov 22, the basement ceiling sensor's RH jumped about 13 points in minutes, followed by the
# sensor at the basement's opposite side and the electrical closet, and more slowly the primary bedroom. A source in
# the basement (laundry or a shower, say) is a plausible reading; the order the sensors respond in is the propagation.

# %%
show_window("2026-11-22 22:05", 60, 180, title="Nov 22 evening: humidity surge (solid RH, dotted ΔT)").show()

# %% [markdown]
# ### House-wide anomaly timeline: occupancy
#
# For each sensor, predict its fast signal from all the others (ridge, fit on the whole period) and standardise the
# residual. A residual over 4σ means the sensor did something the rest of the grid didn't explain. Counting such
# sensors at each 5-minute step gives an unlabeled "something happened" signal.
#
# In ch this picks out a block of activity from about midday Sun Nov 22 to the morning of Wed Nov 25, which is also when
# the indoor temperature was raised: the house was occupied (confirmed by Jake, Dec 7). Outside that block there is a smaller bump most afternoons
# with the outdoor, west-window and electrical-closet sensors, which looks like sun.

# %%
residual_z = ds.residual_z


rz_t, rz_h = residual_z(T[indoor]), residual_z(H[indoor])
flagged = ((rz_t.abs() > 4) | (rz_h.reindex_like(rz_t).abs() > 4)).sum(axis=1)
daily = flagged.tz_convert(LOCAL_TZ).resample("6h").sum()
setpoint_proxy = T[REF].tz_convert(LOCAL_TZ).resample("6h").mean()
fig = go.Figure()
fig.add_bar(x=daily.index, y=daily.values, name="anomalous sensor-steps per 6 h")
fig.add_scatter(x=setpoint_proxy.index, y=setpoint_proxy.values, name=f"{label[REF]} mean °C", yaxis="y2")
fig.update_layout(title="Unexplained multi-sensor activity, against indoor temperature", height=450,
                  yaxis2=dict(title="°C", overlaying="y", side="right"))
fig.show()

# %% [markdown]
# ## 6. Both houses again, detrended
#
# Section 1c clustered raw temperature, whose shape is dominated by shared weather. Here the same indoor sensors are
# clustered on the peak lagged correlation of their 3-hour high-passed temperature (the fast signal used in sections 4
# and 5), again with anonymous ids and the number of clusters chosen by silhouette.

# %%
BT_in = BT.rename(columns=anon)[inner]
R_fast = peak_lagged_corr(BT_in - BT_in.rolling(36, center=True, min_periods=24).mean())
g_fast, labels_fast = explore(1 - R_fast, inner)
describe(g_fast, stats.loc[inner])

# %% [markdown]
# Silhouette scores are lower than for the statistics (the fast signal is noisier) and nearly flat from k=3 up, so
# the coarse splits at k=2 and 3 are the ones to read. Checking them against the metadata:

# %%
print(pd.crosstab(g_fast, meta.loc[inner, "site"]))
for c in sorted(g_fast.unique()):
    print(f"cluster {c}:", list(meta.loc[g_fast[g_fast == c].index, "description"]))
for k in (2, 3):
    print(f"\nat k={k}:")
    print(pd.crosstab(pd.Series(labels_fast[k], index=inner, name="cluster"), meta.loc[inner, "site"]))

# %%
site_of = meta.loc[inner, "site"].to_numpy()
same = (site_of[:, None] == site_of[None, :]) & ~np.eye(len(site_of), dtype=bool)
print(f"mean peak correlation, fast signal: same house {R_fast[same].mean():.2f}, "
      f"different houses {R_fast[site_of[:, None] != site_of[None, :]].mean():.2f}")
order = np.argsort([f"{s}{i}" for s, i in zip(site_of, inner)])
labels_plot = [f"{site_of[i]}: {meta.loc[inner[i], 'description'][:30]}" for i in order]
px.imshow(R_fast[np.ix_(order, order)], x=labels_plot, y=labels_plot, zmin=0, zmax=1, color_continuous_scale="Viridis",
          title="Peak lagged correlation of fast temperature, both houses (ordered by site)").update_layout(height=900).show()

# %% [markdown]
# On the fast signal the first split is again the two houses, because what is left after removing the slow weather is
# each house's own heating. One sensor crosses over: sr's bathroom sensor on top of the medicine cabinet sits with ch,
# and at the finest split it pairs with a ch pantry floor sensor. A likely reading is that neither follows its house's
# heating closely, so its fast signal is mostly its own noise and matches nothing well; untested. (Over Nov 13 to
# 30 no sensor crossed over.) Within sr the next split is the office and guest room against the kitchen, living room,
# bathroom and basement, the same division raw correlation now finds. sr has both a radiator and a minisplit, so a
# candidate interpretation is two heating systems serving different parts of the house; that is untested.

# %% [markdown]
# ## What this shows, and what it doesn't
#
# - **Heating structure is strong and needs no labels.** Heating cycles are visible across the house, and their
#   amplitude and lag per space form a thermal fingerprint of the house.
# - **The coupling map recovers real zones** (heated living spaces, the basement, the bedroom closet, and isolated
#   cupboards) from correlations alone, with lags that order the spaces.
# - **Density matters in the way the project hypothesises**: one random sensor explains almost none of another's
#   short-term behaviour, and the curve keeps rising with every sensor added. Sensors in zones of their own stay
#   unexplained, which is an argument for placing sensors where the existing ones aren't.
# - **The raw baseline already finds real groups** without labels: outdoor versus indoor, then two buildings (by
#   absolute humidity and temperature level), then unusual spots such as a boiler room. Correlation also separates
#   the buildings over Nov 13 to Dec 7, but not over Nov 13 to 30, when shared weather mixed them; level is the robust
#   separator. Within sr, both raw and detrended correlation split the house the same way, possibly by heating system.
#   The level differences between the houses look like how each is run more than its climate.
# - **Events are visible**: closet openings, humidity surges and occupancy stand out as coincident deviations.
#
# Limits: report-on-change at 0.1 °C / ~0.2 % RH steps with up to ~16 min between reports means short, small
# transients (a brief draft from an exterior door) can be missed entirely. And without ground truth these are
# interpretations. A week of hand-noted events (door openings, showers, laundry) or one door contact sensor used only
# for evaluation would turn them into measured detection rates.
