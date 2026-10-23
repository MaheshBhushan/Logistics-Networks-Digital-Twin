# Logistics Networks Digital Twin

![Jupyter Notebook](https://img.shields.io/badge/Jupyter%20Notebook-F37626?style=flat&logo=jupyter&logoColor=white)

A **Digital Twin** simulation for logistics delivery networks with Prophet, SARIMA and pretrained Chronos demand forecasts, capacity planning, and SimPy simulation.

## Overview

This project provides a complete end-to-end solution for modeling and simulating a multi-echelon logistics delivery network. It combines time series forecasting with network simulation to enable data-driven capacity planning and performance optimization.

## Features

| Module | Description |
|--------|-------------|
| **Data Pipeline** | Load, parse, and aggregate delivery transaction data |
| **Exploratory Data Analysis** | Pattern discovery, seasonality analysis, and distribution visualization |
| **Demand Forecasting** | Prophet, SARIMA (with Optuna tuning), and pretrained Chronos-Bolt Tiny on one chronological holdout |
| **Baseline Evaluation** | Holdout errors, CPU prediction latency, and inventory outcomes under identical demand scenarios |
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

- Python 3.12+ (tested with 3.12)
- Jupyter Notebook or JupyterLab

### Dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install notebook
```

### Running on Google Colab or Kaggle

Clone the complete repository and open the notebook from its root so Python can import `forecasting.py` and `inventory.py`. The notebook installs `requirements.txt` on Colab and Kaggle. The first Chronos call downloads the public [Chronos-Bolt Tiny checkpoint](https://huggingface.co/amazon/chronos-bolt-tiny) from Hugging Face; subsequent calls reuse it from the local cache. CPU inference needs no credentials.

## Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/MaheshBhushan/fleettwin.git
   cd fleettwin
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
fleettwin/
├── README.md                      # Project documentation
├── Forecast.ipynb                 # Main analysis notebook
├── forecasting.py                 # Baselines, holdout errors and CPU timings
├── inventory.py                   # Shared SimPy inventory scenarios
├── powerbi_export.py              # CSV tables for the PowerBI dashboard
├── docs/powerbi/README.md         # Dashboard tables, measures and aggregation
├── requirements.txt               # Tested dependency versions
├── test_forecasting.py            # Isolation, alignment and inventory checks
├── test_baselines.py              # Real-model CPU integration check
├── test_powerbi_export.py         # Period separation and metric reaggregation
└── supply_chain_deliveries.csv    # Dataset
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
3. **Chronos-Bolt Tiny**: Pretrained zero-shot median forecast with 10th/90th quantile bounds. It receives training values as a CPU tensor and performs no local fitting. See the [official Chronos implementation](https://github.com/amazon-science/chronos-forecasting).

### Chronological baseline comparison

`compare_models` reserves the last `horizon` weeks (12 by default) for all three models. Prophet fitting and SARIMA tuning use only earlier observations. MAE, RMSE, MAPE and signed bias use predictions on the exact holdout dates. MAPE excludes zero-demand weeks; an entirely zero holdout scores zero for perfect predictions and infinity otherwise. The lowest holdout MAPE selects the winner, with MAE breaking ties. The winner then uses the full history to forecast future weeks. The comparison retains the original holdout predictions.

Inputs accept a weekly Pandas Series with an ordered, contiguous `DatetimeIndex`, or a one-dimensional NumPy array. Arrays receive a synthetic Monday index. Missing dates, nonfinite values and negative demand raise errors. Forecast dates preserve the input weekday.

```python
import numpy as np
import pandas as pd
from forecasting import compare_models, forecast_chronos

weekly = pd.Series(
    100 + 10 * np.sin(np.arange(52)),
    index=pd.date_range("2025-01-06", periods=52, freq="W-MON"),
)
future, comparison = compare_models(weekly, horizon=4, sarima_trials=1)
print(pd.DataFrame(comparison["metrics"]).T)
print(comparison["inventory"])
array_forecast = forecast_chronos(weekly.to_numpy(), horizon=4)
```

`inference_seconds` measures one CPU prediction call for the holdout horizon with `perf_counter`. It excludes model imports, fitting, checkpoint loading and input preparation. `setup_seconds` records fitting/tuning or checkpoint retrieval separately. The cached Chronos loader makes later setup calls cheaper. Timings have no warmup or repetitions and vary with CPU load, thread settings and package versions. They measure local execution, with no general latency claim. Prophet and SARIMA intervals retain their library defaults; Chronos returns an 80% quantile band.

The SimPy comparison replays observed holdout demand, demand increased by 20%, and demand reduced by 20%. Each model uses the same demand, training-mean initial stock, one-week lead time and $0.10 per-piece weekly holding cost. Each forecast defines a receipt for its target week. Orders for later weeks start one lead time earlier; initial stock covers the first week. Receipts precede demand, shortages become lost sales, and end-of-week stock incurs holding cost. Forecast plans stay fixed across scenarios. Outputs include fill rate, served units, stockout units, receipts, ending inventory and holding cost. This weekly inventory experiment is separate from the notebook's delivery-network simulation.

The notebook displays both comparison tables and exports `model_comparison.csv` and `inventory_comparison.csv`. Saved notebook outputs are cleared so rerunning produces measurements for the current environment. No benchmark values are supplied in this repository change.

### PowerBI evaluation dashboard

`powerbi_export.export_powerbi(comparison, out_dir)` writes observed demand, holdout forecast errors, model metrics and service indicators as CSV tables for PowerBI. [docs/powerbi/README.md](docs/powerbi/README.md) documents the train/holdout separation, each table's grain, DAX measures and the aggregation behind every chart.

### Verification

Download the checkpoint once before running the offline integration check:

```bash
python -c 'from forecasting import load_chronos; load_chronos()'
python -m unittest -v test_forecasting test_baselines test_powerbi_export
```

The integration check runs actual Prophet, SARIMA and pretrained Chronos inference on a 44-week slice of the supplied First Mile data with four held-out weeks and one SARIMA tuning trial. It limits PyTorch to one CPU thread. The remaining checks verify holdout isolation, future refitting, date alignment and inventory accounting. These scoped checks do not benchmark the complete dataset or run the full visualization notebook.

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
