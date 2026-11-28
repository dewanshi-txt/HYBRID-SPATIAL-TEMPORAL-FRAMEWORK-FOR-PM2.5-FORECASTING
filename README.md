# Hybrid Spatial-Temporal Framework for PM2.5 Forecasting

## Project Overview
This project develops a hybrid deep learning framework for forecasting PM2.5 concentrations using historical air quality data from multiple monitoring stations in Delhi.

It extends the VMD-Transformer-BiLSTM framework of Muni Lakshmi GK and Mokesh Rayalu G (Frontiers in Environmental Science, 2026, doi: 10.3389/fenvs.2026.1960286) by adding a Graph Attention Network (GAT) layer, so that spatial relationships between monitoring stations are modelled alongside temporal patterns.

The architecture combines:
- **VMD** – decomposes each station's PM2.5 series into intrinsic mode functions (IMFs)
- **Transformer encoder** – models long-range temporal dependencies
- **GAT** – learns attention-weighted relationships between stations
- **BiLSTM** – models sequential dependencies, followed by reconstruction of the forecast

## Forecasting Setup
- **Primary experiment:** daily PM2.5, 1-day-ahead, matching the base paper
- **Target station:** Anand Vihar (the base paper's station), with other stations as graph context

## Dataset
CPCB monitoring data for Delhi, obtained from OpenCity (https://opencity.in) in two parts per station:
- **2017–2023:** monthly tables of hourly readings (PM2.5)
- **2024–2025:** 15-minute readings, aggregated to hourly (at least 3 of 4 valid readings per hour)

The two parts are merged into one hourly series per station, then converted to daily means (a day needs at least 16 valid hours, to be verified against CPCB guidance). The study period is **2019–2025** (2,557 days); 2017–2018 is too sparse to use.

Stations screened: Anand Vihar, Ashok Vihar, Bawana, DTU, IHBAS, ITO, NSIT Dwarka, Shadipur, Sirifort, Wazirpur.

**Current graph nodes (6):** Anand Vihar, Ashok Vihar, Bawana, Wazirpur, ITO, Shadipur.
DTU, IHBAS and NSIT Dwarka are excluded because their PM2.5 levels shift sharply relative to neighbouring stations in 2024–2025. Sirifort is excluded for now because of a 97-day gap and a one-hour clock inconsistency between its two files.

### Data notes and known limitations
- **Reporting cap:** in all 2017–2023 files, hourly values are capped at 500 µg/m³ (long runs of exactly 500.0); the 2024–2025 data is uncapped. Capped hours are flagged (`is_500`, `capped_hours`) and never overwritten.
- **Timestamps:** all datasets are treated as the same local clock time; the `+0000` label in the OpenCity files is removed without any time shift. This was verified against CPCB observations and cross-station correlations.
- **Features:** the current pipeline uses PM2.5 only (pending confirmation of whether other pollutants and meteorological variables are available for 2019–2023).
- **Base paper comparison:** descriptive statistics in the base paper (e.g. mean PM2.5 124.26 µg/m³) do not match the CPCB Anand Vihar record we obtained (mean about 221 µg/m³ before gap filling), so results are compared against our own baselines rather than the paper's reported numbers.

## Methodology
1. Merge each station's two files into a clean hourly series
2. Aggregate to daily means with a minimum-valid-hours rule
3. Chronological train/validation/test split (70/15/15); scaling statistics fitted on the training split only
4. Missing values handled with node-level masks; no interpolation using future observations
5. Baselines on identical splits: persistence, single-station models, and the same architecture without GAT
6. Full model with GAT; ablations on node count and adjacency type (distance-based, correlation-based)

## Project Structure
- `data/raw/` – original OpenCity CSVs (2017–2023 and 2024–2025 per station)
- `data/interim/` – merged hourly series per station
- `data/processed/` – daily series, screening summaries and the model-ready dataset
- `data/stations.csv` – station coordinates used to build graph edges
- `notebooks/` – data analysis and experimentation
- `src/` – preprocessing and implementation scripts
- `models/` – model architectures and saved weights

### Key scripts (`src/`)
- `merge_station_history.py` – parses the 2017–2023 monthly-table files, converts the 2024–2025 files to hourly, merges them, and reports per-year completeness and cap statistics
- `make_daily.py` – converts hourly series to daily means and summarises validity, gaps and cap exposure per station
- `check_alignment.py` – cross-station lag and level checks to detect clock or sensor inconsistencies
- `check_levels.py` – monthly level comparison against a core set of stations
- `build_dataset.py` – builds the aligned, masked, scaled daily dataset for the graph nodes

## Running the Pipeline
```bash
python src/merge_station_history.py
python src/make_daily.py
python src/check_alignment.py
python src/build_dataset.py
```

## Technologies
Python, Pandas, NumPy, Scikit-learn, PyTorch, PyTorch Geometric (for GAT), VMD library, Jupyter Notebook.

## Status
Data collection, timestamp validation, station screening and daily dataset construction are complete or in progress. Baseline models, VMD decomposition and the GAT integration are next.

## Team
Collaborative research project.
