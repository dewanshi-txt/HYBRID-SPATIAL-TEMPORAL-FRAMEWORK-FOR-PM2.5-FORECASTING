import csv, re
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/interim")

# slug -> (historical file, 2024-25 file)
STATIONS = {
    "anand_vihar": ("anand_vihar_2017-2023.csv", "Anand_Vihar_DPCC.csv"),
    "ashok_vihar": ("ashok_vihar_2017-2023.csv", "Ashok_Vihar_DPCC.csv"),
    "bawana":      ("bawana_2017-2023.csv",      "Bawana_DPCC.csv"),
    "dtu":         ("dtu_2017-2023.csv",         "DTU_CPCB.csv"),
    "ihbas":       ("ihbas_2017-2023.csv",       "IHBAS_CPCB.csv"),
    "ito":         ("ito_2017-2023.csv",         "ITO_CPCB.csv"),
    "nsit_dwarka": ("nsit_dwarka_2017-2023.csv", "NSIT_Dwarka_CPCB.csv"),
    "shadipur":    ("shadipur_2017-2023.csv",    "Shadipur_CPCB.csv"),
    "sirifort":    ("sirifort_2017-2023.csv",    "Sirifort_CPCB.csv"),
    "wazirpur":    ("wazirpur_2017-2023.csv",    "Wazirpur_DPCC.csv"),
}

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], 1)}
MONTH_RE = re.compile(r"^\s*([A-Za-z]+)\s*-\s*(\d{4})\s*$")


def parse_historical(path):
    records, skipped, bad_dates = [], [], 0
    year = month = hours = None
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for lineno, row in enumerate(csv.reader(f), 1):
            cells = [c.strip().strip('"') for c in row]
            if not any(cells):
                continue
            first = cells[0]
            if first.lower() == "year":
                year, month, hours = int(float(cells[1])), None, None
                continue
            m = MONTH_RE.match(first)
            if m and m.group(1).lower() in MONTHS:
                month, year = MONTHS[m.group(1).lower()], int(m.group(2))
                hours = [int(h.group(1)) for c in cells[1:]
                         if (h := re.match(r"^(\d{1,2}):", c))]
                continue
            if re.fullmatch(r"\d{1,2}(\.0+)?", first) and month and hours:
                try:
                    base = pd.Timestamp(year=year, month=month, day=int(float(first)))
                except ValueError:
                    bad_dates += 1
                    continue
                for h, v in zip(hours, cells[1:1 + len(hours)]):
                    records.append((base + pd.Timedelta(hours=h),
                                    pd.to_numeric(v, errors="coerce")))
                continue
            skipped.append((lineno, row[:4]))
    s = pd.Series(dict(records), dtype="float64").sort_index()
    print(f"  [hist] {len(records)} cells, {len(records) - len(s)} duplicates, "
          f"{bad_dates} invalid dates, {len(skipped)} unrecognised lines")
    for item in skipped[:5]:
        print("     unrecognised:", item)
    return s


def load_recent(path):
    df = pd.read_csv(path)
    ts_col = next(c for c in df.columns
                  if any(k in c.lower() for k in ("date", "time")))
    pm_col = next(c for c in df.columns
                  if "pm2.5" in c.lower().replace(" ", ""))
    print(f"  [recent] timestamp='{ts_col}', pm2.5='{pm_col}'")
    ts = pd.to_datetime(df[ts_col], errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)          # strip label, no shift
    s = pd.Series(pd.to_numeric(df[pm_col], errors="coerce").values, index=ts)
    s = s[s.index.notna()]
    s = s[~s.index.duplicated(keep="first")]
    g = s.groupby(s.index.floor("h"))
    return g.mean().where(g.count() >= 3)


def process(slug, hist_name, recent_name):
    hist_path, recent_path = RAW / hist_name, RAW / recent_name
    print(f"\n=== {slug} ===")
    if not hist_path.exists() or not recent_path.exists():
        print(f"  SKIPPED, missing: "
              f"{[p.name for p in (hist_path, recent_path) if not p.exists()]}")
        return
    hist, recent = parse_historical(hist_path), load_recent(recent_path)
    print(f"  overlapping timestamps: {len(hist.index.intersection(recent.index))}")
    combined = pd.concat([hist[~hist.index.isin(recent.index)], recent]).sort_index()
    full = pd.date_range(combined.index.min().floor("D"),
                         combined.index.max().ceil("D") - pd.Timedelta(hours=1),
                         freq="h")
    out = combined.reindex(full).rename("PM2.5").to_frame()
    out.index.name = "Timestamp"
    out["is_500"] = out["PM2.5"] == 500

    by_year = out.groupby(out.index.year).agg(
        missing_pct=("PM2.5", lambda x: round(x.isna().mean() * 100, 1)),
        n_exactly_500=("is_500", "sum"),
        max_val=("PM2.5", "max"))
    print(by_year.to_string())

    dec, jan = out.loc["2023-12", "PM2.5"].mean(), out.loc["2024-01", "PM2.5"].mean()
    print(f"  boundary check: mean Dec-2023={dec:.1f}, Jan-2024={jan:.1f}")
    peaks = {}
    for y in range(2018, 2026):
        d = out.loc[str(y), "PM2.5"]
        if d.notna().sum() > 500:
            peaks[y] = int(d.groupby(d.index.hour).mean().idxmax())
    print("  peak hour by year:", peaks)

    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / f"{slug}_hourly.csv")
    print(f"  saved: {OUT / f'{slug}_hourly.csv'}")


if __name__ == "__main__":
    for slug, (h, r) in STATIONS.items():
        process(slug, h, r)