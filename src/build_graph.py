from pathlib import Path
import numpy as np, pandas as pd

PROC = Path("data/processed")
NODES = ["anand_vihar", "ashok_vihar", "bawana", "wazirpur", "ito", "shadipur"]

st = pd.read_csv("data/stations.csv")
st.columns = [c.strip().lower() for c in st.columns]
lon_col = next(c for c in st.columns if c.startswith("long"))
lat_col = next(c for c in st.columns if c.startswith("lat"))
st["slug"] = st["station"].str.strip().str.lower().str.replace(" ", "_")
st = st.set_index("slug").loc[NODES]            # fixes the node order, errors on a missing station

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))

lat, lon = st[lat_col].values, st[lon_col].values
dist = np.array([[haversine(lat[i], lon[i], lat[j], lon[j])
                  for j in range(len(NODES))] for i in range(len(NODES))])
print("== distance matrix (km) ==")
print(pd.DataFrame(dist, index=NODES, columns=NODES).round(1).to_string())

# Gaussian-kernel adjacency: closer stations get larger weights
off = dist[~np.eye(len(NODES), dtype=bool)]
sigma = np.median(off)
adj_dist = np.exp(-(dist ** 2) / (sigma ** 2))
print(f"\n== distance adjacency (Gaussian kernel, sigma = {sigma:.1f} km) ==")
print(pd.DataFrame(adj_dist, index=NODES, columns=NODES).round(2).to_string())

out = dict(nodes=np.array(NODES), dist_km=dist, adj_dist=adj_dist)

# Correlation adjacency, from TRAIN rows only (no leakage), if the dataset exists
npz = PROC / "dataset_daily.npz"
if npz.exists():
    d = np.load(npz, allow_pickle=True)
    i1 = int(d["i1"])
    x, m = d["x"][:i1], d["mask"][:i1] > 0
    x = np.where(m, x, np.nan)
    corr = pd.DataFrame(x, columns=NODES).corr(min_periods=100).values
    print("\n== train-period correlation between stations (daily PM2.5) ==")
    print(pd.DataFrame(corr, index=NODES, columns=NODES).round(2).to_string())
    out["corr"] = corr
else:
    print("\n(dataset_daily.npz not found, run build_dataset.py to add the correlation adjacency)")

np.savez(PROC / "graph.npz", **out)
print("\nsaved", PROC / "graph.npz")