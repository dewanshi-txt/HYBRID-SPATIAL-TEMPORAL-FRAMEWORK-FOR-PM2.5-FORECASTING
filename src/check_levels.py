import pandas as pd
from pathlib import Path

H = pd.DataFrame({f.stem.replace("_hourly", ""):
                  pd.read_csv(f, index_col=0, parse_dates=True)["PM2.5"]
                  for f in sorted(Path("data/interim").glob("*_hourly.csv"))}).loc["2019-01-01":]

core = ["ashok_vihar", "bawana", "wazirpur", "ito", "anand_vihar"]
m = H.resample("MS").mean()
ratio = m.div(m[core].mean(axis=1), axis=0).round(2)
print("monthly ratio to core-5 mean:")
print(ratio.loc["2023-01":, ["dtu", "ihbas", "nsit_dwarka", "shadipur", "sirifort"]].to_string())

d = H["sirifort"].resample("D").count() < 16
run = (d != d.shift()).cumsum()
idx = d.index.to_series()
for k, grp in d.groupby(run):
    if grp.iloc[0] and len(grp) >= 10:
        print("sirifort gap:", idx[grp.index[0]].date(), "to", idx[grp.index[-1]].date(), len(grp), "days")