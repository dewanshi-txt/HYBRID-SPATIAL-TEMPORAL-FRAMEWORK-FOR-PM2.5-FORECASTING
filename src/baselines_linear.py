import numpy as np
from sklearn.linear_model import Ridge

d = np.load("data/processed/dataset_daily.npz", allow_pickle=True)
nodes = [str(s) for s in d["nodes"]]
T, N = nodes.index("anand_vihar"), len(nodes)
mask = d["mask"] > 0
n, i1, i2 = mask.shape[0], int(d["i1"]), int(d["i2"])
L = 14   # lookback in days


def metrics(y, p):
    e = y - p
    return (np.sqrt(np.mean(e ** 2)), np.mean(np.abs(e)),
            1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))


def evaluate(tag, x, mu, sd):
    def build(cols):
        X, y, last, tgt = [], [], [], []
        for t in range(L - 1, n - 1):
            if not mask[t + 1, T]:
                continue                      # no target for that day
            X.append(x[t - L + 1:t + 1][:, cols].ravel())
            y.append(x[t + 1, T])
            last.append(x[t, T] if mask[t, T] else np.nan)
            tgt.append(t + 1)
        return np.array(X), np.array(y), np.array(last), np.array(tgt)

    inv = lambda v: v * sd[T] + mu[T]         # back to ug/m3
    rows = []
    for name, cols in [("ridge, target station only", [T]),
                       ("ridge, all 6 stations", list(range(N)))]:
        X, y, last, tgt = build(cols)
        tr, va, te = tgt < i1, (tgt >= i1) & (tgt < i2), tgt >= i2
        best = min((Ridge(alpha=a).fit(X[tr], y[tr]) for a in [1, 10, 100, 1000]),
                   key=lambda m: np.mean((m.predict(X[va]) - y[va]) ** 2))
        common = te & ~np.isnan(last)         # identical test days for every model
        rows.append((name, metrics(inv(y[common]), inv(best.predict(X[common])))))
        if name.startswith("ridge, target"):
            rows.insert(0, ("persistence (yesterday)",
                            metrics(inv(y[common]), inv(last[common]))))
    print(f"\n== {tag}: test set, {common.sum()} days, units ug/m3 ==")
    print(f"{'model':32s} {'RMSE':>7s} {'MAE':>7s} {'R2':>7s}")
    for name, (r, m, r2) in rows:
        print(f"{name:32s} {r:7.1f} {m:7.1f} {r2:7.3f}")


evaluate("raw", d["x"], d["mu"], d["sd"])
evaluate("clipped at 500", d["x_c500"], d["mu_c500"], d["sd_c500"])