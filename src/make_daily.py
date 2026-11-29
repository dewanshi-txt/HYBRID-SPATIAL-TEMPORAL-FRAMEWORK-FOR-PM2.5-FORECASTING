from pathlib import Path
import pandas as pd

INTERIM = Path("data/interim")
OUT = Path("data/processed")
START = "2019-01-01"
MIN_VALID_HOURS = 16   # a day needs >= 16 valid hours; verify against CPCB's rule before citing

rows = []
for f in sorted(INTERIM.glob("*_hourly.csv")):
    slug = f.stem.replace("_hourly", "")
    h = pd.read_csv(f, index_col=0, parse_dates=True).loc[START:]
    g = h["PM2.5"].groupby(h.index.floor("D"))

    d = pd.DataFrame({
        "pm25_mean": g.mean(),
        "valid_hours": g.count(),
        "capped_hours": h["is_500"].groupby(h.index.floor("D")).sum(),
    })
    gc = h["PM2.5"].clip(upper=500).groupby(h.index.floor("D"))
    d["pm25_mean_c500"] = gc.mean()
    d.loc[d["valid_hours"] < MIN_VALID_HOURS, ["pm25_mean", "pm25_mean_c500"]] = float("nan")
    d["any_capped"] = d["capped_hours"] > 0
    d.index.name = "Date"
    d.to_csv(OUT / f"{slug}_daily.csv")

    ok = d["pm25_mean"].notna()
    # longest run of consecutive missing days
    miss = (~ok).astype(int)
    longest_gap = miss.groupby((~ok).ne((~ok).shift()).cumsum()).sum().max()
    rows.append({
        "station": slug,
        "days": len(d),
        "valid_days_%": round(ok.mean() * 100, 1),
        "longest_gap_days": int(longest_gap),
        "days_any_capped_%": round(d.loc[ok, "any_capped"].mean() * 100, 1),
        "days_6plus_capped_hrs_%": round((d.loc[ok, "capped_hours"] >= 6).mean() * 100, 1),
        "max_daily_mean": round(d["pm25_mean"].max(), 1),
    })

summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
summary.to_csv(OUT / "daily_summary.csv", index=False)