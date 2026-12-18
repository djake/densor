"""Analysis helpers for the structure notebook (structure.py) and the explorer app's Structure page.

Pure functions on readings DataFrames from densor_data.load_readings (columns `ts` in UTC, `name`, `temperature` in °C,
`humidity`, ...) and on per-sensor grids derived from them (a DataFrame with one column per sensor on a regular UTC
time index). Nothing here prints or plots.
"""
import numpy as np
import pandas as pd

STALE = pd.Timedelta("30min")  # sensors report at least every ~16 min, so a longer silence means the sensor is gone
FEATURES = ["mean_T", "sd_T", "daily_range_T", "mean_RH", "mean_AH"]


# ---------------------------------------------------------------- grids and humidity

def fresh_grid(frame, col, index, stale=STALE):
    """Sensors as columns on `index`: the last report within `stale`, else NaN."""
    out = {}
    for name, g in frame.dropna(subset=[col]).groupby("name"):
        g = g.sort_values("ts")[["ts", col]]
        out[name] = pd.merge_asof(pd.DataFrame({"t": index}), g, left_on="t", right_on="ts", direction="backward",
                                  tolerance=stale).set_index("t")[col]
    return pd.DataFrame(out)


def grid(df, col, freq="1min", stale=STALE):
    """One column per sensor on a regular UTC grid: sample-and-hold, masked where the sensor had gone silent."""
    d = df.dropna(subset=[col])
    wide = d.pivot_table(index="ts", columns="name", values=col, aggfunc="last")
    idx = pd.date_range(wide.index.min().ceil(freq), wide.index.max().floor(freq), freq=freq)
    held = wide.reindex(wide.index.union(idx)).ffill().reindex(idx)
    stamps = pd.Series(wide.index, index=wide.index)
    last_seen = pd.DataFrame({c: stamps.where(wide[c].notna()) for c in wide.columns})
    last_seen = last_seen.reindex(last_seen.index.union(idx)).ffill().reindex(idx)
    age = last_seen.rsub(pd.Series(idx, index=idx), axis=0)
    return held.where(age <= stale)


def absolute_humidity(t, rh):
    """Water vapour in g/m³ from °C and %RH (Magnus formula)."""
    return 6.112 * np.exp(17.67 * t / (t + 243.5)) * rh * 2.1674 / (273.15 + t)


def sensor_stats(BT, BH, tz):
    """Per-sensor statistics (FEATURES) from temperature and humidity grids."""
    day = BT.index.tz_convert(tz).date
    return pd.DataFrame({
        "mean_T": BT.mean(), "sd_T": BT.std(),
        "daily_range_T": (BT.groupby(day).max() - BT.groupby(day).min()).median(),  # typical swing within a day
        "mean_RH": BH.mean(), "mean_AH": absolute_humidity(BT, BH).mean(),
    })


# ---------------------------------------------------------------- clustering

def linkage_labels(D, max_k=10):
    """Average-linkage clustering on a distance matrix: labels (1 = largest cluster) for every k from 2 to max_k."""
    clusters, out = [[i] for i in range(len(D))], {}
    while len(clusters) > 1:
        _, a, b = min((D[np.ix_(p, q)].mean(), a, b) for a, p in enumerate(clusters)
                      for b, q in enumerate(clusters) if a < b)
        clusters[a] += clusters.pop(b)
        if len(clusters) <= max_k:
            g = np.zeros(len(D), dtype=int)
            for k, members in enumerate(sorted(clusters, key=len, reverse=True), 1):
                g[members] = k
            out[len(clusters)] = g
    return out


def silhouette(D, g):
    s = []
    for i in range(len(D)):
        own = g == g[i]
        own[i] = False
        if not own.any():
            s.append(0.0)
            continue
        a = D[i, own].mean()
        b = min(D[i, g == c].mean() for c in set(g) if c != g[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def cluster(D, index, max_k=9):
    """Labels at the k with the best silhouette, labels for every k, and the silhouette per k."""
    max_k = min(max_k, len(D) - 1)
    labels = linkage_labels(D, max_k)
    scores = pd.Series({k: silhouette(D, labels[k]) for k in range(2, max_k + 1)}, name="silhouette")
    best = int(scores.idxmax())
    return pd.Series(labels[best], index=index, name="cluster"), labels, scores


def euclid(X):
    Z = ((X - X.mean()) / X.std()).to_numpy()
    return np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))


def peak_lagged_corr(S, max_lag=12):
    """Peak correlation over lags of ±max_lag steps, for every pair of columns (gaps count as the mean)."""
    Z = ((S - S.mean()) / S.std()).fillna(0).to_numpy()
    n = Z.shape[1]
    R = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            R[i, j] = R[j, i] = max(
                np.corrcoef(Z[max(0, -k):len(Z) - max(0, k), i], Z[max(0, k):len(Z) - max(0, -k), j])[0, 1]
                for k in range(-max_lag, max_lag + 1))
    return R


def describe_clusters(groups, X):
    """Each cluster's size and mean statistics."""
    return X.assign(cluster=groups).groupby("cluster")[FEATURES].mean().round(2).assign(
        sensors=groups.value_counts().sort_index())


# ---------------------------------------------------------------- cadence

def cadence(df, label):
    """Per sensor: median and 90th-percentile gap between reports, the typical step, and long silences."""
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
    return pd.DataFrame(rows).round(2).sort_values("median_gap_min")


# ---------------------------------------------------------------- heating cycles

def onsets(x, rise=0.3, within=10, gap="60min"):
    """Starts of heating cycles in a 1-minute series: a rise of `rise` °C within `within` minutes, `gap` apart."""
    d = x.diff(within)
    found, last = [], None
    for t in d.index[d >= rise]:
        if last is None or t - last > pd.Timedelta(gap):
            found.append(x[t - pd.Timedelta(f"{within + 5}min"):t].idxmin())  # start of the rise
            last = t
    return pd.DatetimeIndex(found)


def sharpest_sawtooth(T, cols, rise=0.3, within=10):
    """The sensor with the most rises of `rise` °C within `within` minutes: a good reference for onsets."""
    return max(cols, key=lambda c: int((T[c].diff(within) >= rise).sum()))


def event_triggered(T, on, label, before=30, after=120):
    """Each sensor's mean change from its value at each onset (minutes -before..after), and a response table."""
    lags = np.arange(-before, after + 1)
    pos = T.index.get_indexer(on)
    pos = pos[(pos >= before) & (pos + after < len(T))]
    eta = pd.DataFrame({c: np.nanmean([T[c].values[p + lags] - T[c].values[p] for p in pos], axis=0)
                        for c in T.columns}, index=lags)
    resp = pd.DataFrame({
        "sensor": [label[c] for c in eta.columns],
        "amplitude_C": eta.loc[0:].max().values,
        "t_peak_min": eta.loc[0:].idxmax().values,
        "t_half_min": [eta.loc[0:, c][eta.loc[0:, c] >= eta.loc[0:, c].max() / 2].index.min()
                       if eta.loc[0:, c].max() > 0.05 else np.nan for c in eta.columns],
    }).sort_values("amplitude_C", ascending=False)
    return eta, resp


# ---------------------------------------------------------------- coupling map and density curve

def coupling(T, step="2min", window=90, min_periods=60, max_lag=30):
    """Peak lagged correlation (and its lag in minutes) of the fast signal for every ordered pair of sensors.

    The fast signal is the series on a `step` grid minus a centred rolling mean over `window` steps. Positive lag:
    the column sensor follows the row sensor.
    """
    X = T.resample(step).mean()
    fast = (X - X.rolling(window, center=True, min_periods=min_periods).mean()).dropna(how="all")
    Z = ((fast - fast.mean()) / fast.std()).fillna(0)
    A, cols, L = Z.values, list(Z.columns), max_lag
    minutes = pd.Timedelta(step).total_seconds() / 60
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
                    best = (r, minutes * k)
            C[i, j], LAG[i, j] = best
    return pd.DataFrame(C, index=cols, columns=cols), pd.DataFrame(LAG, index=cols, columns=cols)


def zones(C, label, threshold=0.6):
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


def ridge_r2(train_x, train_y, test_x, test_y, alpha=1.0):
    mx, my = train_x.mean(0), train_y.mean()
    xa, ya = train_x - mx, train_y - my
    beta = np.linalg.solve(xa.T @ xa + alpha * np.eye(xa.shape[1]), xa.T @ ya)
    pred = (test_x - mx) @ beta + my
    return 1 - ((test_y - pred) ** 2).sum() / ((test_y - test_y.mean()) ** 2).sum()


def density_curve(T, cols, label, ks=None, draws=10, seed=0):
    """Out-of-sample R² of each target's 5-minute series from k random other sensors (ridge, first half -> second).

    Returns one row per (signal, target, k, draw) for the fast (3 h high-passed) and raw signals.
    """
    X5 = T.resample("5min").mean()
    signals = {"fast": (X5 - X5.rolling(36, center=True, min_periods=24).mean()), "raw": X5}
    rng = np.random.default_rng(seed)
    ks = ks or [1, 2, 3, 5, 8, 12, 16, len(cols) - 1]
    scores = []
    for kind, S in signals.items():
        S = S.dropna()
        train = S.index < S.index[len(S) // 2]
        for target in cols:
            others = [c for c in cols if c != target]
            for k in ks:
                for _ in range(draws if k < len(others) else 1):
                    pick = list(rng.choice(others, k, replace=False))
                    scores.append((kind, label[target], k, ridge_r2(
                        S.loc[train, pick].values, S.loc[train, target].values,
                        S.loc[~train, pick].values, S.loc[~train, target].values)))
    return pd.DataFrame(scores, columns=["signal", "target", "k", "r2"])


# ---------------------------------------------------------------- events

def coincident_rises(T, H, cols, d_temp=0.3, d_rh=2, within=10, min_sensors=3, gap="60min"):
    """Times when at least `min_sensors` of `cols` rose by `d_temp` °C or `d_rh` %RH within `within` minutes.

    Returns the start of each episode (episodes `gap` apart), the count moving at each step, and the rises.
    """
    d_t, d_h = T[cols].diff(within), H[cols].diff(within)
    moving = ((d_t >= d_temp) | (d_h >= d_rh)).sum(axis=1)
    hits = moving.index[moving >= min_sensors]
    starts = hits[np.r_[True, (hits[1:] - hits[:-1]) > pd.Timedelta(gap)]] if len(hits) else hits
    return starts, moving, d_t, d_h


def episodes_table(starts, moving, d_t, d_h, tz, span="20min"):
    return pd.DataFrame([{"start": t.tz_convert(tz).strftime("%a %b %d %H:%M"),
                          "sensors moving": int(moving[t:t + pd.Timedelta(span)].max()),
                          "max rise °C": d_t[t:t + pd.Timedelta(span)].max().max(),
                          "max rise %RH": d_h[t:t + pd.Timedelta(span)].max().max()} for t in starts]).round(1)


def residual_z(G):
    """Per sensor, the standardised residual of its fast 5-minute signal predicted from all the others (ridge)."""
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
