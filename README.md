# Hybrid Spatial-Temporal Framework for PM2.5 Forecasting

## Project Overview
This project focuses on developing a hybrid deep learning framework for forecasting PM2.5 concentrations using historical air quality data from multiple monitoring stations across Delhi-NCR.

The proposed architecture combines VMD, Transformer, BiLSTM and Graph Attention Networks (GAT) to capture temporal patterns and spatial relationships in air pollution data.

## Forecasting Horizons
- 1-hour ahead
- 6-hour ahead
- 24-hour ahead

## Dataset
Historical CPCB air quality datasets (2024–2025) will be used for model training, validation and testing. The latest available observations will subsequently be used for forecasting.

## Project Structure
- `data/` – Raw and processed datasets
- `notebooks/` – Data analysis and experimentation
- `src/` – Data preprocessing and implementation
- `models/` – Model architectures and saved weights

## Technologies
Python, Pandas, NumPy, Scikit-learn, PyTorch and Jupyter Notebook.

## Team
Collaborative research project.