
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

files = sorted(DATA_DIR.glob("*.csv"))

stations = {}

for file in files:

    df = pd.read_csv(file, low_memory=False)

    timestamp_col = next(
        col for col in df.columns
        if "timestamp" in col.lower() or "datetime" in col.lower()
    )

    pm25_col = next(
        col for col in df.columns
        if "pm2.5" in col.lower()
    )

    raw = df[timestamp_col].astype("string").str.strip()

    aware_mask = raw.str.contains(
        r"(?:Z|[+-]\d{2}:?\d{2})$",
        case=False,
        na=False
    )

    aware = pd.to_datetime(
        raw[aware_mask],
        errors="coerce",
        utc=True
    )

    naive = pd.to_datetime(
        raw[~aware_mask],
        errors="coerce"
    )

    pm25 = pd.to_numeric(
        df[pm25_col],
        errors="coerce"
    )

    # Scenario A: naive timestamps are IST.
    time_a = pd.Series(
        pd.NaT, index=df.index, dtype="datetime64[ns]"
    )

    time_a.loc[aware_mask] = (
        aware.dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )

    time_a.loc[~aware_mask] = naive

    # Scenario B: all timestamps represent UTC.
    time_b = pd.Series(
        pd.NaT, index=df.index, dtype="datetime64[ns]"
    )

    time_b.loc[aware_mask] = (
        aware.dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )

    time_b.loc[~aware_mask] = (
        naive.dt.tz_localize("UTC")
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )

    name = file.stem

    stations[name] = {
        "A": pd.Series(pm25.values, index=time_a)
            .dropna()
            .groupby(level=0).mean(),

        "B": pd.Series(pm25.values, index=time_b)
            .dropna()
            .groupby(level=0).mean()
    }

# Compare correlations at different time lags.
def compare_scenario(scenario):

    print(f"\n========== SCENARIO {scenario} ==========")

    reference_names = ["ITO_CPCB", "DTU_CPCB"]

    for reference_name in reference_names:

        reference = stations[reference_name][scenario]

        for name, data in stations.items():

            if name == reference_name:
                continue

            other = data[scenario]

            best_corr = None
            best_lag = None
            zero_corr = None

            # Test offsets from -24 to +24 hours.
            for lag in range(-96, 97):

                aligned = pd.concat(
                    [
                        reference.rename("reference"),
                        other.shift(lag).rename("other")
                    ],
                    axis=1
                ).dropna()

                if len(aligned) < 1000:
                    continue

                corr = aligned["reference"].corr(
                    aligned["other"]
                )

                if lag == 0:
                    zero_corr = corr

                if pd.notna(corr):
                    if best_corr is None or corr > best_corr:
                        best_corr = corr
                        best_lag = lag

            print(
                f"{reference_name} vs {name}: "
                f"zero-lag correlation={zero_corr:.3f}, "
                f"best lag={best_lag / 4:.2f} hours, "
                f"best correlation={best_corr:.3f}"
            )


compare_scenario("A")
compare_scenario("B")
