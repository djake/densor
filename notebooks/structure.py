# %% [markdown]
# # Densor: structure in unlabeled temperature and humidity
#
# Can a dense grid of plain temperature and humidity sensors show more than "it was X degrees here", with no other
# sensor types and no labels? This notebook works through one site (`SITE`, default `ch`, which has the most sensors)
# and finds four kinds of structure:
#
# 1. **Reporting cadence**: what the sensors can and can't see.
# 2. **Heating cycles**: every heating cycle shows up across the house, and each space has its own response amplitude and lag.
# 3. **A coupling map learned from the data**: lagged correlations group the sensors into thermal zones, and a
#    density curve shows how much of each sensor's short-term behaviour the others explain as sensors are added.
# 4. **Events**: coincident deviations across sensors, such as a closet door opening, a humidity surge spreading
#    through the basement, and the house being occupied.
# 5. **Which house**: pooling both sites with the labels hidden, the same correlations sort every indoor sensor into
#    the right house.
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

LOCAL_TZ = dd.LOCAL_TZ
SITE = "ch"
START = "2026-11-13"  # most ch sensors were placed by Nov 12
STALE = pd.Timedelta("30min")  # ch sensors report at least every ~16 min, so a longer silence means the sensor is gone
con, roots = dd.connect()

# %%
everything = dd.load_readings(con, roots)  # both sites, for section 5
df = everything[(everything["site"] == SITE) & (everything["ts"] >= pd.Timestamp(START, tz="UTC"))]
desc = df.groupby("name")["description"].max()
label = {n: (d or n[-6:]) for n, d in desc.items()}  # short labels for plots
pd.set_option("display.max_colwidth", None)
df.groupby("name").agg(description=("description", "max"), rows=("ts", "size"), last=("ts_local", "max"))

# %% [markdown]
# ## 1. Reporting cadence
#
# The SNZB-02 sensors report when a value changes by more than a threshold, plus a periodic heartbeat. Between reports
# the true value is within the threshold of the last report, so the right way to put them on a common time grid is
# sample-and-hold (forward fill), not interpolation. A sensor that has been silent longer than `STALE` has dropped
# off and is masked instead.
#
# What to look for: the median gap (how quickly a slow change is seen), the longest gap (the heartbeat) and the
# smallest step (resolution). A transient smaller than one step, or shorter than a report, is invisible.

# %%
rows = []
for name, g in df.dropna(subset=["temperature"]).groupby("name"):
    g = g.sort_values("ts")
    gap = g["ts"].diff().dt.total_seconds()
    gap = gap[gap > 1]  # temperature and humidity can arrive as separate messages a fraction of a second apart
    steps_t = g["temperature"].diff().abs()
    steps_h = g["humidity"].dropna().diff().abs()
    rows.append(dict(sensor=label[name], median_gap_min=gap.median() / 60, p90_gap_min=gap.quantile(.9) / 60,
                     temp_step_median=steps_t[steps_t > 0].median(), rh_step_median=steps_h[steps_h > 0].median(),
                     silent_over_1h=int((gap > 3600).sum())))
pd.DataFrame(rows).round(2).sort_values("median_gap_min")


# %%
def grid(col, freq="1min"):
    """One column per sensor on a regular UTC grid: sample-and-hold, masked where the sensor had gone silent."""
    d = df.dropna(subset=[col])
    wide = d.pivot_table(index="ts", columns="name", values=col, aggfunc="last")
    idx = pd.date_range(wide.index.min().ceil(freq), wide.index.max().floor(freq), freq=freq)
    held = wide.reindex(wide.index.union(idx)).ffill().reindex(idx)
    stamps = pd.Series(wide.index, index=wide.index)
    last_seen = pd.DataFrame({c: stamps.where(wide[c].notna()) for c in wide.columns})
    last_seen = last_seen.reindex(last_seen.index.union(idx)).ffill().reindex(idx)
    age = last_seen.rsub(pd.Series(idx, index=idx), axis=0)
    return held.where(age <= STALE)


T = grid("temperature")
H = grid("humidity")
# Drop sensors that are missing for more than a fifth of the period (dead battery, moved, not yet placed).
keep = T.columns[T.notna().mean() > 0.8]
print("dropped (mostly missing):", [label[c] for c in T.columns.difference(keep)])
T, H = T[keep], H.reindex(columns=keep)
outside = [c for c in T.columns if "outside" in label[c].lower()]
indoor = [c for c in T.columns if c not in outside]

# %% [markdown]
# ## 2. Heating cycles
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


def onsets(x, rise=0.3, within=10, gap="60min"):
    d = x.diff(within)
    found, last = [], None
    for t in d.index[d >= rise]:
        if last is None or t - last > pd.Timedelta(gap):
            found.append(x[t - pd.Timedelta(f"{within + 5}min"):t].idxmin())  # start of the rise
            last = t
    return pd.DatetimeIndex(found)


on = onsets(T[REF])
interval = pd.Series(on).diff().dt.total_seconds().div(60)
print(f"{len(on)} heating onsets; median interval {interval.median():.0f} min "
      f"(quartiles {interval.quantile(.25):.0f}-{interval.quantile(.75):.0f})")

lags = np.arange(-30, 121)
pos = T.index.get_indexer(on)
pos = pos[(pos >= 30) & (pos + 120 < len(T))]
eta = pd.DataFrame({c: np.nanmean([T[c].values[p + lags] - T[c].values[p] for p in pos], axis=0) for c in T.columns},
                   index=lags)
resp = pd.DataFrame({
    "sensor": [label[c] for c in eta.columns],
    "amplitude_C": eta.loc[0:].max().values,
    "t_peak_min": eta.loc[0:].idxmax().values,
    "t_half_min": [eta.loc[0:, c][eta.loc[0:, c] >= eta.loc[0:, c].max() / 2].index.min()
                   if eta.loc[0:, c].max() > 0.05 else np.nan for c in eta.columns],
}).sort_values("amplitude_C", ascending=False)
resp.round(2)

# %%
order = resp["sensor"].tolist()
px.imshow(eta.rename(columns=label)[order].T, aspect="auto", color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
          labels=dict(x="minutes after heating onset", y="", color="°C"),
          title="Average response to a heating cycle, by sensor").update_layout(height=650).show()

# %% [markdown]
# ## 3. Coupling map learned from the data
#
# Remove the slow part of each signal (a 3-hour centred rolling mean), so what is left is the short-term dynamics:
# heating cycles, door openings, sun. Then for each pair of sensors, take the highest correlation over lags of ±60
# minutes, and the lag where it occurs. Positive lag: the column sensor follows the row sensor.

# %%
X = T.resample("2min").mean()
fast = (X - X.rolling(90, center=True, min_periods=60).mean()).dropna(how="all")
Z = ((fast - fast.mean()) / fast.std()).fillna(0)
A, cols, L = Z.values, list(Z.columns), 30  # 30 steps of 2 min
C = np.full((len(cols), len(cols)), np.nan)
LAG = np.zeros_like(C)
for i in range(len(cols)):
    for j in range(len(cols)):
        best = (-1.0, 0)
        for k in range(-L, L + 1):
            a = A[max(0, -k):len(A) - max(0, k), i]
            b = A[max(0, k):len(A) - max(0, -k), j]
            r = float(np.corrcoef(a, b)[0, 1])
            if r > best[0]:
                best = (r, 2 * k)
        C[i, j], LAG[i, j] = best
C = pd.DataFrame(C, index=cols, columns=cols)
LAG = pd.DataFrame(LAG, index=cols, columns=cols)


def zones(C, threshold=0.6):
    """Connected groups of sensors whose fast signals correlate above `threshold`."""
    left, groups = set(C.index), []
    while left:
        todo, group = [left.pop()], set()
        while todo:
            n = todo.pop()
            group.add(n)
            new = {m for m in left if C.loc[n, m] >= threshold}
            left -= new
            todo += list(new)
        groups.append(sorted(group, key=label.get))
    return sorted(groups, key=len, reverse=True)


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
def ridge_r2(train_x, train_y, test_x, test_y, alpha=1.0):
    mx, my = train_x.mean(0), train_y.mean()
    xa, ya = train_x - mx, train_y - my
    beta = np.linalg.solve(xa.T @ xa + alpha * np.eye(xa.shape[1]), xa.T @ ya)
    pred = (test_x - mx) @ beta + my
    return 1 - ((test_y - pred) ** 2).sum() / ((test_y - test_y.mean()) ** 2).sum()


X5 = T.resample("5min").mean()
signals = {"fast": (X5 - X5.rolling(36, center=True, min_periods=24).mean()), "raw": X5}
rng = np.random.default_rng(0)
ks = [1, 2, 3, 5, 8, 12, 16, len(cols) - 1]
scores = []
for kind, S in signals.items():
    S = S.dropna()
    train = S.index < S.index[len(S) // 2]
    for target in cols:
        others = [c for c in cols if c != target]
        for k in ks:
            for _ in range(10 if k < len(others) else 1):
                pick = list(rng.choice(others, k, replace=False))
                scores.append((kind, label[target], k, ridge_r2(S.loc[train, pick].values, S.loc[train, target].values,
                                                                 S.loc[~train, pick].values, S.loc[~train, target].values)))
scores = pd.DataFrame(scores, columns=["signal", "target", "k", "r2"])
curve = scores.groupby(["signal", "k"])["r2"].median().reset_index()
px.line(curve, x="k", y="r2", color="signal", markers=True, title="Median out-of-sample R² vs number of other sensors",
        labels={"k": "other sensors used", "r2": "median R²"}).update_yaxes(range=[-0.1, 1]).show()

# %%
# Per target, for the fast signal. Sensors in zones of their own stay near zero however many others are added:
# nothing else in the grid sees what they see.
scores[scores["signal"] == "fast"].groupby(["target", "k"])["r2"].median().unstack().round(2)

# %% [markdown]
# ## 4. Events
#
# ### Closet door signature
#
# The bedroom closet sensors form their own zone: they don't follow the heating cycles, so anything that moves several
# of them at once is an event in the closet. Below are times when at least three of them rose by ≥0.3 °C or ≥2 % RH
# within 10 minutes. Warm, humid room air entering all at once is what a door opening looks like.

# %%
closet = [c for c in T.columns if "bedroom closet" in label[c].lower()]
d_t, d_h = T[closet].diff(10), H[closet].diff(10)
moving = ((d_t >= 0.3) | (d_h >= 2)).sum(axis=1)
hits = moving.index[moving >= 3]
starts = hits[np.r_[True, (hits[1:] - hits[:-1]) > pd.Timedelta("60min")]] if len(hits) else hits
pd.DataFrame([{"start": t.tz_convert(LOCAL_TZ).strftime("%a %b %d %H:%M"),
               "sensors moving": int(moving[t:t + pd.Timedelta("20min")].max()),
               "max rise °C": d_t[t:t + pd.Timedelta("20min")].max().max(),
               "max rise %RH": d_h[t:t + pd.Timedelta("20min")].max().max()} for t in starts]).round(1)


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
def residual_z(G):
    X = G.resample("5min").mean()
    F = (X - X.rolling(36, center=True, min_periods=24).mean()).dropna()
    out = {}
    for c in F.columns:
        o = [x for x in F.columns if x != c]
        xa, ya = F[o].values - F[o].values.mean(0), F[c].values - F[c].values.mean()
        beta = np.linalg.solve(xa.T @ xa + np.eye(len(o)), xa.T @ ya)
        r = ya - xa @ beta
        out[c] = pd.Series(r / r.std(), index=F.index)
    return pd.DataFrame(out)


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
# ## 5. Which house is each sensor in?
#
# The simplest structure to expect is that the sensors sit in two different houses. Here the sensors from both sites
# are pooled and the site is hidden: each sensor is one column, named only by its index. They are clustered into two
# groups on the peak lagged correlation (±60 min) of their 3-hour high-passed temperature, and only then compared with
# the true site.
#
# The window is Nov 13 to Nov 30, when both sites were reporting (sr was offline Dec 1 to 6). The outdoor sensors are
# left out because they are not in either house; they are compared with each other separately below.

# %%
W0, W1 = pd.Timestamp("2026-11-13", tz="UTC"), pd.Timestamp("2026-11-30", tz="UTC")
both = everything.dropna(subset=["temperature"])
both = both[(both["ts"] >= W0) & (both["ts"] < W1)]
wide = both.pivot_table(index="ts", columns="name", values="temperature", aggfunc="last")
idx5 = pd.date_range(W0, W1, freq="5min", inclusive="left")
P = wide.reindex(wide.index.union(idx5)).ffill().reindex(idx5)
P = P.loc[:, P.notna().mean() > 0.97]  # present for nearly the whole window
pdesc = both.groupby("name")["description"].max().fillna("")
true_site = both.groupby("name")["site"].first()
outdoor = [c for c in P.columns if "outside" in pdesc[c].lower()]
pooled = P.drop(columns=outdoor)


def peak_lagged_corr(S, max_lag=12):
    """Peak correlation over lags of ±max_lag steps, for every pair of columns."""
    Z = ((S - S.mean()) / S.std()).fillna(0).values
    n = Z.shape[1]
    R = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            R[i, j] = R[j, i] = max(
                np.corrcoef(Z[max(0, -k):len(Z) - max(0, k), i], Z[max(0, k):len(Z) - max(0, -k), j])[0, 1]
                for k in range(-max_lag, max_lag + 1))
    return R


def two_clusters(S):
    """Average-linkage agglomerative clustering on 1 - correlation, stopped at two clusters (numbered 1 and 2)."""
    R = peak_lagged_corr(S)
    D = 1 - R
    clusters = [[i] for i in range(len(R))]
    while len(clusters) > 2:
        _, a, b = min((D[np.ix_(p, q)].mean(), a, b) for a, p in enumerate(clusters)
                      for b, q in enumerate(clusters) if a < b)
        clusters[a] += clusters.pop(b)
    groups = np.zeros(len(R), dtype=int)
    for k, members in enumerate(sorted(clusters, key=len, reverse=True), 1):
        groups[members] = k
    return R, groups


results = {}
for kind, S in {"raw": pooled,
                "fast (3 h high-pass)": pooled - pooled.rolling(36, center=True, min_periods=24).mean()}.items():
    R, groups = two_clusters(S.dropna(how="all"))
    results[kind] = R
    print(kind)
    print(pd.crosstab(pd.Series(groups, index=S.columns, name="cluster"), true_site[S.columns].rename("true site")), "\n")

# %% [markdown]
# On the fast signal the two clusters are exactly the two houses. On the raw temperature they are not: raw
# temperature in both houses mostly follows the same weather and the time of day, so several sr sensors land with
# ch. The houses separate on what is specific to each, its own heating system's cycles.
#
# The heatmap orders the sensors by their true site to show the block structure: strong within each house, near zero
# between them.

# %%
R = results["fast (3 h high-pass)"]
order = sorted(range(len(pooled.columns)), key=lambda i: (true_site[pooled.columns[i]], pooled.columns[i]))
names = [f"{true_site[pooled.columns[i]]}: {pdesc[pooled.columns[i]][:30] or pooled.columns[i][-6:]}" for i in order]
s_arr = true_site[pooled.columns].to_numpy()
same = (s_arr[:, None] == s_arr[None, :]) & ~np.eye(len(s_arr), dtype=bool)
print(f"mean peak correlation: same house {R[same].mean():.2f}, different houses {R[s_arr[:, None] != s_arr[None, :]].mean():.2f}")
px.imshow(R[np.ix_(order, order)], x=names, y=names, zmin=0, zmax=1, color_continuous_scale="Viridis",
          title="Peak lagged correlation of fast temperature, both houses (ordered by true site)").update_layout(height=900).show()

# %% [markdown]
# The two outdoor sensors, one per house, track each other (they share the weather) with the best match at about zero
# lag. So the two sites' timestamps agree to within the 5-minute grid.

# %%
if len(outdoor) == 2:
    a, b = P[outdoor[0]], P[outdoor[1]]
    lagcorr = pd.Series({5 * k: a.corr(b.shift(k)) for k in range(-24, 25, 3)}, name="r")
    print(f"{pdesc[outdoor[0]]} vs {pdesc[outdoor[1]]}: best r={lagcorr.max():.2f} at {lagcorr.idxmax():+d} min")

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
# - **The two houses separate cleanly**: with the site hidden, the fast temperature signal puts every indoor sensor
#   in the right house. Raw temperature does not, because both houses follow the same weather.
# - **Events are visible**: closet openings, humidity surges and occupancy stand out as coincident deviations.
#
# Limits: report-on-change at 0.1 °C / ~0.2 % RH steps with up to ~16 min between reports means short, small
# transients (a brief draft from an exterior door) can be missed entirely. And without ground truth these are
# interpretations. A week of hand-noted events (door openings, showers, laundry) or one door contact sensor used only
# for evaluation would turn them into measured detection rates.
