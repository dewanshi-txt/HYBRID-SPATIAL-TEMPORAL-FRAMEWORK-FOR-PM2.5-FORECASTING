
import pandas as pd
from pathlib import Path

for file in sorted(Path("data/raw").glob("*.csv")):

    df = pd.read_csv(file, low_memory=False)

    timestamp_col = next(
        col for col in df.columns
        if "timestamp" in col.lower() or "datetime" in col.lower()
    )

    timestamps = df[timestamp_col].dropna().astype(str)

    print("\n===================================")
    print("FILE:", file.name)
    print("===================================")
    print("First timestamp:", timestamps.iloc[0])
    print("Last timestamp:", timestamps.iloc[-1])

    timezone_count = timestamps.str.contains(
        r"(Z|[+-]\d{2}:?\d{2})$",
        case=False,
        regex=True
    ).sum()

    print("Explicit timezone timestamps:", timezone_count)
    print("Naive timestamps:", len(timestamps) - timezone_count)
