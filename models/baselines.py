"""
Baselines for 1-day-ahead PM2.5 forecasting (Anand Vihar): Persistence, Ridge, RF, XGBoost.
PM2.5-only. Two variants: "single" (own history) and "multi" (adds the other 5 stations' lags).

Evaluation protocol:
  * chronological split by DATE: test = last 370 days (as in the base paper), val = 15% of days before it, train = rest
  * causal imputation only: forward-fill limited to 2 days (never backward-fill / interpolate)
  * BOTH variants and ALL models are scored on exactly the same test days
    (target(t+1) observed, today(t) observed, and features available for both variants)
  * scaler (Ridge) fitted on train only; hyper-parameters chosen on validation; final models refit on train+val
  * metrics: RMSE, MAE, MAPE, R2, skill vs persistence, block-bootstrap 95% CI for RMSE,
    PAIRED block-bootstrap 95% CI for (RMSE_model - RMSE_persistence), winter / non-winter RMSE
Input: daily_pm25.csv (wide: date + one column per station, raw ug/m3, blanks = missing)
Run:   python baselines.py   (from the models/ folder)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# ----------------------------- CONFIG ---------------------------------
DATA_PATH = "../data/processed/daily_pm25.csv"
DATE_COL = "date"
TARGET = "anand_vihar"
N_LAGS = 7            # own-station lags (day t, t-1, ...)
N_LAGS_OTHER = 3      # lags of other stations (multi variant)
FFILL_LIMIT = 2       # max consecutive days a gap may be forward-filled (causal)
TEST_DAYS = 370       # same test length as the base paper
VAL_FRAC = 0.15
SEEDS = [42, 43, 44]  # RF / XGBoost are re-fitted with each seed; metrics reported as mean
N_BOOT, BLOCK = 2000, 7
# ----------------------------------------------------------------------


def load(path):
    df = pd.read_csv(path, parse_dates=[DATE_COL]).set_index(DATE_COL).sort_index()
    return df.asfreq("D")


def build(df, multi):
    filled = df.ffill(limit=FFILL_LIMIT)          # causal: only past values are used
    y_f = filled[TARGET]
    X = pd.DataFrame(index=df.index)
    for k in range(N_LAGS):
        X[f"{TARGET}_lag{k}"] = y_f.shift(k)
    X["roll_mean_7"] = y_f.rolling(7, min_periods=4).mean()
    X["roll_std_7"] = y_f.rolling(7, min_periods=4).std()
    nxt = df.index + pd.Timedelta(days=1)         # calendar of the day being predicted
    X["dow_sin"], X["dow_cos"] = np.sin(2*np.pi*nxt.day_of_week/7), np.cos(2*np.pi*nxt.day_of_week/7)
    X["doy_sin"], X["doy_cos"] = np.sin(2*np.pi*nxt.day_of_year/365.25), np.cos(2*np.pi*nxt.day_of_year/365.25)
    if multi:
        for c in df.columns:
            if c != TARGET:
                for k in range(N_LAGS_OTHER):
                    X[f"{c}_lag{k}"] = filled[c].shift(k)
    y = df[TARGET].shift(-1)                      # RAW next-day value (never filled)
    today_raw = df[TARGET]                        # RAW today's value -> persistence forecast
    return X, y, today_raw


def split_dates(index):
    end = index.max()
    test_start = end - pd.Timedelta(days=TEST_DAYS - 1)
    n_val = int(round(VAL_FRAC * len(index)))
    val_start = test_start - pd.Timedelta(days=n_val)
    return val_start, test_start


def prepare(df, multi):
    X, y, today = build(df, multi)
    ok = pd.concat([X, y.rename("y"), today.rename("pers")], axis=1).dropna()
    val_start, test_start = split_dates(df.index)
    return {"cols": list(X.columns),
            "tr": ok[ok.index < val_start],
            "va": ok[(ok.index >= val_start) & (ok.index < test_start)],
            "te": ok[ok.index >= test_start]}


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def metrics(y, p):
    return {"RMSE": rmse(y, p),
            "MAE": float(mean_absolute_error(y, p)),
            "MAPE": float(np.mean(np.abs((y - p) / y)) * 100),
            "R2": float(r2_score(y, p))}


def boot_indices(n, rng):
    nb = int(np.ceil(n / BLOCK))
    for _ in range(N_BOOT):
        starts = rng.integers(0, n - BLOCK + 1, nb)
        yield np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:n]


def bootstrap_cis(y, p, p_pers, seed=0):
    """95% CI of the model's RMSE, and PAIRED 95% CI of RMSE(model) - RMSE(persistence)."""
    rng = np.random.default_rng(seed)
    e_m, e_p = (y - p) ** 2, (y - p_pers) ** 2
    r_m, diff = [], []
    for idx in boot_indices(len(y), rng):
        a, b = np.sqrt(e_m[idx].mean()), np.sqrt(e_p[idx].mean())
        r_m.append(a); diff.append(a - b)
    return np.percentile(r_m, [2.5, 97.5]), np.percentile(diff, [2.5, 97.5])


def run_variant(name, prep, te):
    cols, tr, va = prep["cols"], prep["tr"], prep["va"]
    print(f"\n########## VARIANT: {name} ({len(cols)} features) ##########")
    print(f"train={len(tr)}  val={len(va)}  test={len(te)} (of {TEST_DAYS} calendar days)")
    print(f"test: {te.index.min().date()} -> {te.index.max().date()}")
    Xtr, ytr, Xva, yva, Xte, yte = tr[cols], tr["y"], va[cols], va["y"], te[cols], te["y"]
    Xtv, ytv = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])

    preds, seed_rmse = {}, {}
    preds["Persistence"] = te["pers"].values

    # Ridge
    sc = StandardScaler().fit(Xtr)
    best_a = min([0.01, 0.1, 1, 10, 100, 1000],
                 key=lambda a: rmse(yva, Ridge(alpha=a).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xva))))
    sc2 = StandardScaler().fit(Xtv)
    preds["Ridge"] = Ridge(alpha=best_a).fit(sc2.transform(Xtv), ytv).predict(sc2.transform(Xte))
    print(f"Ridge alpha={best_a}")

    # Random Forest
    grid = [(n, d, l) for n in (200, 500) for d in (6, 10, None) for l in (1, 5)]
    best = min(grid, key=lambda g: rmse(yva, RandomForestRegressor(
        n_estimators=g[0], max_depth=g[1], min_samples_leaf=g[2], n_jobs=-1,
        random_state=SEEDS[0]).fit(Xtr, ytr).predict(Xva)))
    ps = [RandomForestRegressor(n_estimators=best[0], max_depth=best[1], min_samples_leaf=best[2],
                                n_jobs=-1, random_state=s).fit(Xtv, ytv).predict(Xte) for s in SEEDS]
    preds["RandomForest"] = ps[0]
    seed_rmse["RandomForest"] = [rmse(yte, p) for p in ps]
    print(f"RF params (n_est, depth, leaf)={best}")

    # XGBoost
    xp = dict(learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
              reg_lambda=1.0, objective="reg:squarederror", n_jobs=-1)
    m = XGBRegressor(n_estimators=2000, early_stopping_rounds=50, random_state=SEEDS[0], **xp)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    best_n = int(m.best_iteration) + 1
    ps = [XGBRegressor(n_estimators=best_n, random_state=s, **xp).fit(Xtv, ytv).predict(Xte) for s in SEEDS]
    preds["XGBoost"] = ps[0]
    seed_rmse["XGBoost"] = [rmse(yte, p) for p in ps]
    print(f"XGBoost n_estimators={best_n}")

    # ---- evaluation ----
    yv = yte.values
    winter = te.index.month.isin([11, 12, 1, 2])
    pers = np.asarray(preds["Persistence"])
    pers_rmse = rmse(yv, pers)
    rows = []
    for k, p in preds.items():
        p = np.asarray(p)
        r = metrics(yv, p)
        ci, dci = bootstrap_cis(yv, p, pers)
        r.update({"RMSE_CI95": f"[{ci[0]:.1f}, {ci[1]:.1f}]",
                  "Skill_vs_pers_%": 100 * (1 - r["RMSE"] / pers_rmse),
                  "dRMSE_vs_pers": r["RMSE"] - pers_rmse,
                  "dRMSE_CI95": "-" if k == "Persistence" else f"[{dci[0]:.1f}, {dci[1]:.1f}]",
                  "Signif_vs_pers": "-" if k == "Persistence" else ("YES" if (dci[0] > 0 or dci[1] < 0) else "no"),
                  "RMSE_winter": rmse(yv[winter], p[winter]),
                  "RMSE_other": rmse(yv[~winter], p[~winter])})
        if k in seed_rmse:
            r["RMSE_seed_mean±std"] = f"{np.mean(seed_rmse[k]):.2f}±{np.std(seed_rmse[k]):.2f}"
        rows.append(pd.Series(r, name=k))
    res = pd.DataFrame(rows).sort_values("RMSE")
    num = res.select_dtypes("number").columns
    res[num] = res[num].round(3)
    print(f"\n=== TEST RESULTS [{name}] (ug/m3; n={len(yv)}; winter days={winter.sum()}) ===")
    print(res.to_string())
    res.to_csv(f"baseline_results_{name}.csv")
    out = pd.DataFrame(preds, index=te.index); out.insert(0, "actual", yv)
    out.to_csv(f"baseline_predictions_{name}.csv")


def main():
    df = load(DATA_PATH)
    print(f"Loaded {df.shape}, missing % in target = {df[TARGET].isna().mean()*100:.1f}")
    prep = {"single": prepare(df, False), "multi": prepare(df, True)}
    common = prep["single"]["te"].index.intersection(prep["multi"]["te"].index)
    print(f"Common test days used for BOTH variants: {len(common)}")
    for name in ("single", "multi"):
        run_variant(name, prep[name], prep[name]["te"].loc[common])


if __name__ == "__main__":
    main()
