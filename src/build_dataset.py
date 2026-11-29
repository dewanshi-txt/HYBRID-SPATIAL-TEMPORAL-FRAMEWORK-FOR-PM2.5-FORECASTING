from pathlib import Path
import numpy as np, pandas as pd

PROC = Path("data/processed")
NODES = ["anand_vihar", "ashok_vihar", "bawana", "wazirpur", "ito", "shadipur"]
TARGET = "anand_vihar"

D = {s: pd.read_csv(PROC / f"{s}_daily.csv", index_col=0, parse_dates=True) for s in NODES}
idx = D[NODES[0]].index
pm  = pd.DataFrame({s: D[s]["pm25_mean"] for s in NODES}).reindex(idx)
cap = pd.DataFrame({s: D[s]["capped_hours"] for s in NODES}).reindex(idx).fillna(0)
mask = pm.notna()

n = len(idx); i1, i2 = int(n * 0.70), int(n * 0.85)
split = {"train": slice(0, i1), "val": slice(i1, i2), "test": slice(i2, n)}
print("== chronological split ==")
for k, sl in split.items():
    print(f"{k:5s} {idx[sl][0].date()} -> {idx[sl][-1].date()}  ({len(idx[sl])} days)")

# scaling statistics from TRAIN rows only
mu, sd = pm.iloc[:i1].mean(), pm.iloc[:i1].std()
print("\ntrain mean per node:", mu.round(1).to_dict())

# --- NEW: second version of the data, hourly values clipped at 500 before averaging ---
pm_c = pd.DataFrame({s: D[s]["pm25_mean_c500"] for s in NODES}).reindex(idx)
mu_c, sd_c = pm_c.iloc[:i1].mean(), pm_c.iloc[:i1].std()
scaled_c = ((pm_c - mu_c) / sd_c).fillna(0.0)
print("train mean per node (clipped version):", mu_c.round(1).to_dict())

print("\n== valid days % per node and split ==")
print((pd.DataFrame({k: mask.iloc[sl].mean() for k, sl in split.items()}) * 100).round(1))
print("\n== days with ALL nodes valid (%) ==")
print({k: round(mask.iloc[sl].all(axis=1).mean() * 100, 1) for k, sl in split.items()})
print("== days with target valid AND >=4 of 6 nodes valid (%) ==")
ok = mask[TARGET] & (mask.sum(axis=1) >= 4)
print({k: round(ok.iloc[sl].mean() * 100, 1) for k, sl in split.items()})
print("\n== capped days (any 500-cap hour) by split, target node ==")
print({k: round((cap[TARGET].iloc[sl] > 0).mean() * 100, 1) for k, sl in split.items()})

scaled = ((pm - mu) / sd).fillna(0.0)          # missing -> 0, mask says it's missing
np.savez(PROC / "dataset_daily.npz",
         x=scaled.values.astype("float32"), mask=mask.values.astype("float32"),
         capped_hours=cap.values.astype("float32"), dates=idx.values.astype("datetime64[D]"),
         nodes=np.array(NODES), mu=mu.values, sd=sd.values, i1=i1, i2=i2,
         # --- NEW: the clipped-at-500 version ---
         x_c500=scaled_c.values.astype("float32"),
         mu_c500=mu_c.values, sd_c500=sd_c.values)
print("\nsaved", PROC / "dataset_daily.npz")