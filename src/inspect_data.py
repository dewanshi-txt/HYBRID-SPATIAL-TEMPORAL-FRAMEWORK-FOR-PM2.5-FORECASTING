
import pandas as pd

files = {
    "ITO": "data/raw/ITO_CPCB.csv",
    "DTU": "data/raw/DTU_CPCB.csv"
}

hourly_data = {}

# STEP 1: Read and aggregate both station datasets
for station, file in files.items():

    df = pd.read_csv(file)

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], errors="coerce"
    )

    df = df.dropna(subset=["Timestamp"])
    df = df.set_index("Timestamp").sort_index()

    hourly = df["PM2.5 (ug/m3)"].resample("1h").agg(
        ["mean", "count"]
    )

    hourly_data[station] = hourly["mean"].where(
        hourly["count"] >= 3
    )

# STEP 2: Align both stations
combined = pd.DataFrame({
    "ITO": hourly_data["ITO"],
    "DTU": hourly_data["DTU"]
})

# STEP 3: Missing-hour gap analysis
print("\n========== MISSING DATA GAP ANALYSIS ==========")

for station in ["ITO", "DTU"]:

    missing = combined[station].isna()

    groups = (missing != missing.shift()).cumsum()

    gap_lengths = missing.groupby(groups).sum()
    gap_lengths = gap_lengths[gap_lengths > 0]

    print("\nStation:", station)

    print("Total missing hours:", missing.sum())

    print("Number of missing gaps:", len(gap_lengths))

    print("Longest missing gap:",
          gap_lengths.max() if len(gap_lengths) else 0)

    print("Gaps of 1 hour:",
          (gap_lengths == 1).sum())

    print("Gaps of 2-6 hours:",
          ((gap_lengths >= 2) & (gap_lengths <= 6)).sum())

    print("Gaps of 7-24 hours:",
          ((gap_lengths >= 7) & (gap_lengths <= 24)).sum())

    print("Gaps longer than 24 hours:",
          (gap_lengths > 24).sum())

# STEP 4: Check simultaneous missing hours
both_missing = combined.isna().all(axis=1)

print("\n========== SIMULTANEOUS MISSING HOURS ==========")

print("Hours missing at both stations:", both_missing.sum())

print("Hours missing only at ITO:",
      (combined["ITO"].isna() & combined["DTU"].notna()).sum())

print("Hours missing only at DTU:",
      (combined["DTU"].isna() & combined["ITO"].notna()).sum())
print("\n========== MISSING HOURS BY GAP DURATION ==========")

for station in ["ITO", "DTU"]:

    missing = combined[station].isna()
    groups = (missing != missing.shift()).cumsum()

    gap_lengths = missing.groupby(groups).sum()
    gap_lengths = gap_lengths[gap_lengths > 0]

    categories = {
        "1 hour": gap_lengths == 1,
        "2-3 hours": (gap_lengths >= 2) & (gap_lengths <= 3),
        "4-6 hours": (gap_lengths >= 4) & (gap_lengths <= 6),
        "7-24 hours": (gap_lengths >= 7) & (gap_lengths <= 24),
        "More than 24 hours": gap_lengths > 24
    }

    total_missing = gap_lengths.sum()

    print(f"\nStation: {station}")

    for category, condition in categories.items():

        missing_hours = gap_lengths[condition].sum()

        percentage = (
            missing_hours / total_missing * 100
            if total_missing > 0 else 0
        )

        print(
            f"{category}: {missing_hours} hours "
            f"({percentage:.2f}%)"
        )

# STEP 5: FEATURE COMPLETENESS ANALYSIS

print("\n========== FEATURE COMPLETENESS ANALYSIS ==========")

for station, file in files.items():

    df = pd.read_csv(file)

    # Remove rows with invalid timestamps
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], errors="coerce"
    )
    df = df.dropna(subset=["Timestamp"])

    print(f"\n{'=' * 45}")
    print(f"STATION: {station}")
    print(f"{'=' * 45}")

    total_rows = len(df)
    feature_results = []

    for column in df.columns:

        if column == "Timestamp":
            continue

        # Convert sensor readings to numeric.
        # Invalid non-numeric entries are counted as missing.
        numeric_values = pd.to_numeric(
            df[column], errors="coerce"
        )

        # Keep measurement columns even if they are completely empty.
        # Measurement column names contain units in parentheses.
        if "(" not in column or ")" not in column:
            continue

        missing_count = numeric_values.isna().sum()
        available_count = numeric_values.notna().sum()

        missing_percentage = (
            missing_count / total_rows * 100
        )

        if missing_percentage == 100:
            category = "Completely empty"
        elif missing_percentage <= 20:
            category = "Good"
        elif missing_percentage <= 40:
            category = "Moderate"
        elif missing_percentage <= 50:
            category = "High missingness"
        else:
            category = "Very high missingness"

        feature_results.append({
            "Feature": column,
            "Available": available_count,
            "Missing": missing_count,
            "Missing (%)": round(missing_percentage, 2),
            "Category": category
        })

    result = pd.DataFrame(feature_results)

    result = result.sort_values(
        by="Missing (%)",
        ascending=True
    )

    print(result.to_string(index=False))

    print("\nTotal numeric features:", len(result))
    print("Completely empty features:",
          (result["Category"] == "Completely empty").sum())
    print("Features with <=20% missingness:",
          (result["Missing (%)"] <= 20).sum())
