
import pandas as pd
from pathlib import Path

file_path = Path("data/raw/anand_vihar_2017-2023.csv")

df = pd.read_csv(file_path)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nLast 5 rows:")
print(df.tail())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

# Identify the timestamp column
for col in df.columns:
    if "time" in col.lower() or "date" in col.lower():
        print("\nTimestamp column:", col)
        print("First values:")
        print(df[col].head(5).tolist())
        print("Last values:")
        print(df[col].tail(5).tolist())
