
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

START = pd.Timestamp("2024-01-01 00:00:00")
END = pd.Timestamp("2025-12-31 23:45:00")

EXPECTED = pd.date_range(
    start=START,
    end=END,
    freq="15min"
)

results = []

print("\n========== CORRECTED STATION SCREENING ==========")

for file in sorted(DATA_DIR.glob("*.csv")):

    print(f"\nInspecting: {file.name}")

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

    # Identify timestamps with an explicit UTC offset or Z suffix.
    aware_mask = raw.str.contains(
        r"(?:Z|[+-]\d{2}:?\d{2})$",
        case=False,
        regex=True,
        na=False
    )

    cleaned = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    # Convert explicitly timezone-aware timestamps from UTC to IST.
    if aware_mask.any():

        aware = pd.to_datetime(
            raw[aware_mask],
            errors="coerce",
            utc=True
        )

        cleaned.loc[aware_mask] = (
            aware.dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )

    # Keep timezone-naive timestamps unchanged.
    if (~aware_mask).any():

        naive = pd.to_datetime(
            raw[~aware_mask],
            errors="coerce"
        )

        cleaned.loc[~aware_mask] = naive

    df["timestamp_clean"] = cleaned

    invalid_count = df["timestamp_clean"].isna().sum()

    df = df.dropna(subset=["timestamp_clean"])

    duplicate_count = df["timestamp_clean"].duplicated().sum()

    df[pm25_col] = pd.to_numeric(
        df[pm25_col],
        errors="coerce"
    )

    # Average duplicate readings for screening purposes.
    station_data = (
        df.groupby("timestamp_clean")[pm25_col]
        .mean()
        .sort_index()
    )

    # Count timestamps that are absent from the source file.
    missing_timestamps = len(
        EXPECTED.difference(station_data.index)
    )

    # Align readings to the common local study period.
    station_data = station_data.reindex(EXPECTED)

    valid_pm25 = station_data.notna().sum()
    missing_pm25 = station_data.isna().sum()

    results.append({
        "Station file": file.name,
        "Total rows": len(df) + invalid_count,
        "Invalid timestamps": invalid_count,
        "Unique timestamps": df["timestamp_clean"].nunique(),
        "Duplicate timestamps": duplicate_count,
        "First date": station_data.first_valid_index(),
        "Last date": station_data.last_valid_index(),
        "Valid PM2.5 readings": valid_pm25,
        "Missing PM2.5 readings": missing_pm25,
        "PM2.5 missing (%)": round(
            missing_pm25 / len(EXPECTED) * 100, 2
        ),
        "Missing timestamps": missing_timestamps
    })

summary = pd.DataFrame(results)

summary = summary.sort_values("PM2.5 missing (%)")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "station_screening_summary.csv"

summary.to_csv(output_file, index=False)

print("\n========== FINAL STATION COMPARISON ==========")
print(summary.to_string(index=False))

print("\nExpected timestamps:", len(EXPECTED))
print("Study period:", START, "to", END)
print("Summary saved to:", output_file)
