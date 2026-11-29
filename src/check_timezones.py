
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

START = "2024-01-01 00:00:00"
END = "2025-12-31 23:45:00"

expected_index = pd.date_range(
    start=START,
    end=END,
    freq="15min"
)

results = []

for file in sorted(RAW_DIR.glob("*.csv")):

    print(f"Inspecting: {file.name}")

    df = pd.read_csv(file)

    timestamp_col = next(
        col for col in df.columns
        if "timestamp" in col.lower()
    )

    pm25_col = next(
        col for col in df.columns
        if "pm2.5" in col.lower()
    )

    raw_timestamps = df[timestamp_col].astype("string").str.strip()

    # Identify timestamps with explicit timezone information.
    has_timezone = raw_timestamps.str.contains(
        r"(Z|[+-]\d{2}:?\d{2})$",
        case=False,
        na=False
    )

    # Parse timezone-aware timestamps as UTC and convert to IST.
    timestamps = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    if has_timezone.any():
        aware = pd.to_datetime(
            raw_timestamps[has_timezone],
            errors="coerce",
            utc=True
        )

        timestamps.loc[has_timezone] = (
            aware.dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )

    # Keep timezone-naive timestamps unchanged.
    if (~has_timezone).any():
        naive = pd.to_datetime(
            raw_timestamps[~has_timezone],
            errors="coerce"
        )

        timestamps.loc[~has_timezone] = naive

    df["timestamp_clean"] = timestamps
    df[pm25_col] = pd.to_numeric(
        df[pm25_col],
        errors="coerce"
    )

    invalid_timestamps = df["timestamp_clean"].isna().sum()

    df = df.dropna(subset=["timestamp_clean"])

    duplicate_timestamps = df["timestamp_clean"].duplicated().sum()

    # Average duplicate PM2.5 readings for station screening.
    df = (
        df.groupby("timestamp_clean")[pm25_col]
        .mean()
        .sort_index()
    )

    df = df.reindex(expected_index)

    valid_pm25 = df.notna().sum()
    missing_pm25 = df.isna().sum()

    results.append({
        "Station file": file.name,
        "Invalid timestamps": invalid_timestamps,
        "Duplicate timestamps": duplicate_timestamps,
        "First date": df.first_valid_index(),
        "Last date": df.last_valid_index(),
        "Valid PM2.5 readings": valid_pm25,
        "Missing PM2.5 readings": missing_pm25,
        "PM2.5 missing (%)": round(
            missing_pm25 / len(expected_index) * 100, 2
        )
    })

summary = pd.DataFrame(results)

summary = summary.sort_values("PM2.5 missing (%)")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

summary.to_csv(
    OUTPUT_DIR / "station_screening_summary.csv",
    index=False
)

print("\n========== CORRECTED STATION COMPARISON ==========")
print(summary.to_string(index=False))
print("\nExpected 15-minute timestamps:", len(expected_index))
print("Saved station_screening_summary.csv")
