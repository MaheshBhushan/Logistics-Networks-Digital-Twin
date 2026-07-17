# Logistics Networks Digital Twin

![Jupyter Notebook](https://img.shields.io/badge/Jupyter%20Notebook-F37626?style=flat&logo=jupyter&logoColor=white)

A comprehensive **Digital Twin** simulation for logistics delivery networks, featuring demand forecasting with Prophet and SARIMA models, capacity planning, and discrete-event simulation using SimPy.

## Overview

This project provides a complete end-to-end solution for modeling and simulating a multi-echelon logistics delivery network. It combines time series forecasting with network simulation to enable data-driven capacity planning and performance optimization.

## Features

| Module | Description |
|--------|-------------|
| **Data Pipeline** | Load, parse, and aggregate delivery transaction data |
| **Exploratory Data Analysis** | Pattern discovery, seasonality analysis, and distribution visualization |
| **Demand Forecasting** | Comparative analysis: Prophet vs SARIMA (with Optuna hyperparameter tuning) |
| **Capacity Planning** | Safety buffer calculation, trigger points, and batch size optimization |
| **Network Simulation** | Discrete-event simulation using SimPy for multi-echelon delivery flow |
| **KPI Dashboard** | MAPE, Fill Rate, Throughput, Transit Time metrics |

## Dataset

- **Records**: 126,255 daily delivery transactions
- **Time Span**: January 2020 - June 2025 (5.5 years)
- **Segmentation**: BusinessType (First Mile, Middle Mile, Final Mile)
- **Target Variable**: NumberOfPieces (delivery volume)

### Data Schema

| Column | Description |
|--------|-------------|
| `WorkDate` | Date of delivery transaction |
| `Customer` | Customer name (Amazon, Home Depot, etc.) |
| `Location` | Delivery location/city |
| `BusinessType` | Mile type: First Mile, Middle Mile, Final Mile |
| `OrderCount` | Number of orders |
| `NumberOfPieces` | Total pieces delivered |
| `TotalRevenue` | Revenue generated |

## Installation

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab

### Dependencies

```bash
pip install pandas numpy plotly simpy statsmodels prophet scipy optuna openpyxl
```

### Running on Google Colab or Kaggle

The notebook auto-detects the environment and installs required packages automatically.

## Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/MaheshBhushan/Logistics-Networks-Digital-Twin.git
   cd Logistics-Networks-Digital-Twin
   ```

2. Open the Jupyter notebook:
   ```bash
   jupyter notebook Forecast.ipynb
   ```

3. Run all cells sequentially to:
   - Load and preprocess the delivery data
   - Perform exploratory data analysis
   - Train and compare forecasting models
   - Run the delivery network simulation
   - View KPI dashboards

## Project Structure

```
Logistics-Networks-Digital-Twin/
├── README.md                      # Project documentation
├── Forecast.ipynb                 # Main analysis notebook
├── supply_chain_deliveries.csv   # Dataset
└── .ipynb_checkpoints/           # Jupyter checkpoints
```

## Key Parameters

| Parameter | Default Value | Description |
|-----------|---------------|-------------|
| `HOLDING_COST_PER_PIECE_PER_WEEK` | $0.10 | Storage cost at hub |
| `TRANSIT_COST_PER_PIECE` | $0.25 | Average transit cost |
| `DEFAULT_FORECAST_HORIZON` | 12 weeks | Forecast planning horizon |
| `DEFAULT_SERVICE_LEVEL` | 95% | Target service level |
| `FIRST_MILE_TRANSIT_HOURS` | 8.0 | First mile transit time |
| `MIDDLE_MILE_TRANSIT_HOURS` | 12.0 | Middle mile transit time |
| `FINAL_MILE_TRANSIT_HOURS` | 4.0 | Final mile transit time |

## Methodology

### Forecasting Models

1. **Prophet**: Facebook's time series forecasting library with automatic seasonality detection
2. **SARIMA**: Seasonal ARIMA with Optuna-based hyperparameter optimization

### Simulation Approach

- **Discrete-Event Simulation**: Using SimPy to model the flow of deliveries through the network
- **Multi-Echelon Design**: First Mile → Middle Mile → Final Mile pipeline
- **Stochastic Elements**: Variable transit times and demand patterns

## Course Information

- **Course**: MDM - Production and Logistics Management
- **Institution**: Technische Hochschule Deggendorf | Campus Cham
- **Semester**: Winter Semester 2025/26

## License

This project is for educational purposes as part of the PLM portfolio work.
