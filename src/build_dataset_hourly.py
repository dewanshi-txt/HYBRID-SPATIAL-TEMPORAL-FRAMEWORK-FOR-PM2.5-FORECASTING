from pathlib import Path
import numpy as np, pandas as pd

NODES = ["anand_vihar", "ashok_vihar", "bawana", "wazirpur", "ito", "shadipur"]
PROC = Path("data/processed")
TRAIN_END, VAL_END = pd.Timestamp("2023-11-24 23:00"), pd.Timestamp("2024-12-12 23:00")

raw = pd.DataFrame({s: pd.read_csv(f"data/interim/{s}_hourly.csv", index_col=0,
                                   parse_dates=True)["PM2.5"] for s in NODES})
raw = raw.loc["2019-01-01":"2025-12-31"]
raw.to_csv(PROC / "hourly_6nodes.csv")             # raw values, cap included

clip = raw.clip(upper=500)                          # one ceiling for all splits
mask = clip.notna()
i1 = int((clip.index <= TRAIN_END).sum())
i2 = int((clip.index <= VAL_END).sum())
mu, sd = clip.iloc[:i1].mean(), clip.iloc[:i1].std()   # train rows only
x = ((clip - mu) / sd).fillna(0.0)

print("== hourly split ==")
for name, a, b in [("train", 0, i1), ("val", i1, i2), ("test", i2, len(clip))]:
    print(f"{name:5s} {clip.index[a]} -> {clip.index[b-1]}  ({b-a} hours, "
          f"all 6 valid: {mask.iloc[a:b].all(axis=1).mean()*100:.1f}%)")
print("\nvalid hours % per node:", (mask.mean() * 100).round(1).to_dict())

np.savez(PROC / "dataset_hourly.npz",
         x_c500=x.values.astype("float32"), mask=mask.values.astype("float32"),
         capped=(raw == 500).values.astype("float32"),
         times=np.array(clip.index.strftime("%Y-%m-%d %H:%M")),
         nodes=np.array(NODES), mu=mu.values, sd=sd.values, i1=i1, i2=i2)
print("saved", PROC / "dataset_hourly.npz")