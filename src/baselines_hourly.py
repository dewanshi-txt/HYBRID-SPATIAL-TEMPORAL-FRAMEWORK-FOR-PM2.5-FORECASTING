import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

NODES = ["anand_vihar", "ashok_vihar", "bawana", "wazirpur", "ito", "shadipur"]
T, N, L = 0, len(NODES), 6          # target = anand_vihar, lookback = 6 hours
TRAIN_END, VAL_END = "2023-11-24 23:00", "2024-12-12 23:00"   # same dates as the daily split

H = pd.DataFrame({s: pd.read_csv(f"data/interim/{s}_hourly.csv", index_col=0,
                                 parse_dates=True)["PM2.5"] for s in NODES})
H = H.loc["2019-01-01":"2025-12-31"].clip(upper=500)    # same ceiling in every split
train_rows = H.index <= TRAIN_END
mu, sd = H[train_rows].mean().values, H[train_rows].std().values
A = ((H - mu) / sd).values
ok = ~np.isnan(A)
allok = ok.all(axis=1).astype(int)
win = np.convolve(allok, np.ones(L, dtype=int), mode="full")[:len(allok)]  # win[t]==L: last L hours all valid
times = H.index

print(f"{'horizon':>7s} {'persistence':>12s} {'target only':>12s} {'all 6':>8s} {'test n':>8s}   (test RMSE, ug/m3)")
for h in (1, 6, 24):
    t = np.arange(L - 1, len(A) - h)
    t = t[(win[t] == L) & ok[t + h, T]]
    y, last = A[t + h, T], A[t, T]
    delta, when = y - last, times[t + h]
    tr = when <= TRAIN_END
    va = (when > TRAIN_END) & (when <= VAL_END)
    te = when > VAL_END

    def fit(cols):
        X = np.stack([A[t - k][:, cols] for k in range(L)], axis=1).reshape(len(t), -1)
        ms = [Ridge(alpha=a).fit(X[tr], delta[tr]) for a in (1, 10, 100, 1000, 10000)]
        m = min(ms, key=lambda m: np.mean((m.predict(X[va]) - delta[va]) ** 2))
        return m.predict(X[te]) + last[te]

    rm = lambda p: np.sqrt(np.mean(((p - y[te]) * sd[T]) ** 2))
    print(f"{h:>6d}h {rm(last[te]):12.1f} {rm(fit([T])):12.1f} {rm(fit(list(range(N)))):8.1f} {te.sum():8d}")