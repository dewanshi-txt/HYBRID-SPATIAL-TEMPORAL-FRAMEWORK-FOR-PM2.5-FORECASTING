import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

NODES = ["anand_vihar", "ashok_vihar", "bawana", "wazirpur", "ito", "shadipur"]
T, N, L = 0, len(NODES), 6
TRAIN_END, VAL_END = "2023-11-24 23:00", "2024-12-12 23:00"

H = pd.DataFrame({s: pd.read_csv(f"data/interim/{s}_hourly.csv", index_col=0,
                                 parse_dates=True)["PM2.5"] for s in NODES})
H = H.loc["2019-01-01":"2025-12-31"].clip(upper=500)
train_rows = H.index <= TRAIN_END
mu, sd = H[train_rows].mean().values, H[train_rows].std().values
A = ((H - mu) / sd).values
ok = ~np.isnan(A)
allok = ok.all(axis=1).astype(int)
win = np.convolve(allok, np.ones(L, dtype=int), mode="full")[:len(allok)]
times = H.index
rng = np.random.default_rng(0)


def hour_feats(ts):
    h = ts.hour.values
    return np.column_stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                            np.sin(4 * np.pi * h / 24), np.cos(4 * np.pi * h / 24)])


print(f"{'horizon':>7s} {'persistence':>12s} {'target+hour':>12s} {'all6+hour':>10s}   "
      f"{'gain (target - all6)':>22s}   (test RMSE, ug/m3)")
for h in (1, 6, 24):
    t = np.arange(L - 1, len(A) - h)
    t = t[(win[t] == L) & ok[t + h, T]]
    y, last = A[t + h, T], A[t, T]
    delta, when = y - last, times[t + h]
    tr = when <= TRAIN_END
    va = (when > TRAIN_END) & (when <= VAL_END)
    te = when > VAL_END
    F = hour_feats(when)

    def fit(cols):
        X = np.stack([A[t - k][:, cols] for k in range(L)], axis=1).reshape(len(t), -1)
        X = np.hstack([X, F])
        ms = [Ridge(alpha=a).fit(X[tr], delta[tr]) for a in (1, 10, 100, 1000, 10000)]
        m = min(ms, key=lambda m: np.mean((m.predict(X[va]) - delta[va]) ** 2))
        return m.predict(X[te]) + last[te]

    sq = lambda p: ((p - y[te]) * sd[T]) ** 2
    s_last, s_t, s_all = sq(last[te]), sq(fit([T])), sq(fit(list(range(N))))

    # bootstrap over whole days, so autocorrelated hours stay together
    codes, _ = pd.factorize(when[te].normalize())
    nd, cnt = codes.max() + 1, np.bincount(codes)
    da, db = np.bincount(codes, weights=s_t), np.bincount(codes, weights=s_all)
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, nd, nd)
        diffs.append(np.sqrt(da[i].sum() / cnt[i].sum()) - np.sqrt(db[i].sum() / cnt[i].sum()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    r = lambda s: np.sqrt(s.mean())
    print(f"{h:>6d}h {r(s_last):12.1f} {r(s_t):12.1f} {r(s_all):10.1f}   "
          f"{r(s_t) - r(s_all):6.1f}  [{lo:5.1f}, {hi:5.1f}]")