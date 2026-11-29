import numpy as np
from sklearn.linear_model import Ridge

d = np.load("data/processed/dataset_daily.npz", allow_pickle=True)
nodes = [str(s) for s in d["nodes"]]
T, N = nodes.index("anand_vihar"), len(nodes)
mask = d["mask"] > 0
n, i1, i2 = mask.shape[0], int(d["i1"]), int(d["i2"])


def run(x, sd, L, cols):
    X, y, last, tgt = [], [], [], []
    for t in range(L - 1, n - 1):
        if not (mask[t, T] and mask[t + 1, T]):
            continue
        X.append(x[t - L + 1:t + 1][:, cols].ravel())
        y.append(x[t + 1, T]); last.append(x[t, T]); tgt.append(t + 1)
    X, y, last, tgt = map(np.array, (X, y, last, tgt))
    tr, va, te = tgt < i1, (tgt >= i1) & (tgt < i2), tgt >= i2
    delta = y - last                                   # predict the change from yesterday
    models = [Ridge(alpha=a).fit(X[tr], delta[tr]) for a in [1, 10, 100, 1000, 10000]]
    best = min(models, key=lambda m: np.mean((m.predict(X[va]) - delta[va]) ** 2))
    rmse = lambda p: np.sqrt(np.mean(((p - y[te]) * sd[T]) ** 2))
    return rmse(last[te]), rmse(best.predict(X[te]) + last[te]), te.sum()


for tag, key in [("raw", ""), ("clipped at 500", "_c500")]:
    x, sd = d["x" + key], d["sd" + key]
    print(f"\n== {tag}: test RMSE (ug/m3), model predicts change from yesterday ==")
    print(f"{'lookback':>8s} {'persistence':>12s} {'target only':>12s} {'all 6':>8s} {'days':>6s}")
    for L in (1, 2, 3, 7):
        p, a, days = run(x, sd, L, [T])
        _, b, _ = run(x, sd, L, list(range(N)))
        print(f"{L:8d} {p:12.1f} {a:12.1f} {b:8.1f} {days:6d}")