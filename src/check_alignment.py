import pandas as pd
from pathlib import Path

files = sorted(Path("data/interim").glob("*_hourly.csv"))
H = pd.DataFrame({f.stem.replace("_hourly", ""):
                  pd.read_csv(f, index_col=0, parse_dates=True)["PM2.5"] for f in files})
H = H.loc["2019-01-01":]

# --- A. clock-alignment test: diurnal pattern vs the median of the other stations ---
anom = H - H.rolling(24, center=True, min_periods=18).mean()
periods = {"2019-2023": slice("2019-01-01", "2023-12-31"),
           "2024-2025": slice("2024-01-01", "2025-12-31")}
rows = []
for st in H.columns:
    ref = anom.drop(columns=st).median(axis=1)
    for name, sl in periods.items():
        a, r = anom[st].loc[sl], ref.loc[sl]
        cors = {L: a.corr(r.shift(L)) for L in range(-12, 13)}
        best = max(cors, key=lambda k: cors[k] if pd.notna(cors[k]) else -9)
        rows.append(dict(station=st, period=name, best_lag_h=best,
                         corr_lag0=round(cors[0], 3)))
res = pd.DataFrame(rows).pivot(index="station", columns="period",
                               values=["best_lag_h", "corr_lag0"])
print("== A. best lag (hours) vs other stations; expect 0 in both periods ==")
print(res.to_string())

# --- B. level check: yearly mean relative to the all-station mean ---
yearly = H.groupby(H.index.year).mean()
ratio = yearly.div(yearly.mean(axis=1), axis=0).T.round(2)
print("\n== B. yearly mean / all-station mean (watch for jumps at 2023 -> 2024) ==")
print(ratio.to_string())