# PowerBI forecast evaluation dashboard

`powerbi_export.py` turns the output of `compare_models` into four CSV tables. PowerBI Desktop loads them through **Get data → Text/CSV**. This repository ships no `.pbix` file. Build the report from the tables, measures and page layouts below.

```python
from forecasting import compare_models
from powerbi_export import export_powerbi

future, comparison = compare_models(weekly_demand, horizon=12)
export_powerbi(comparison, "powerbi_data")
```

## Period separation

`compare_models` splits the weekly series chronologically. Training weeks fit Prophet, tune SARIMA and set initial inventory. The final `horizon` weeks form the holdout. `build_tables` raises an error when the periods overlap or when a forecast date differs from a holdout date.

- `weekly_demand` labels every week `train` or `holdout`.
- `forecast_errors` and `service_indicators` contain holdout rows only.
- No table contains in-sample fitted values. Error charts therefore show only out-of-sample performance.

Add `period` as a page-level filter on evaluation pages and set it to `holdout`.

## Tables and grain

| Table | Grain | Columns |
|---|---|---|
| `weekly_demand` | one row per week | `week_start`, `observed_demand` (pieces), `period` |
| `forecast_errors` | one row per model and holdout week | `week_start`, `model`, `period`, `horizon_step`, `observed_demand`, `forecast`, `lower`, `upper`, `error`, `abs_error`, `squared_error`, `abs_pct_error` |
| `model_metrics` | one row per model | `mape`, `rmse`, `mae`, `bias`, `inference_seconds`, `setup_seconds`, `is_champion`, `train_weeks`, `holdout_weeks`, `train_end`, `holdout_start` |
| `service_indicators` | one row per model and demand scenario | `scenario`, `model`, `fill_rate`, `stockout_rate`, `served_units`, `stockout_units`, `received_units`, `demand_units`, `ending_inventory`, `holding_cost`, `period` |

`error` equals observed demand minus forecast. A positive error means under-forecasting. `abs_pct_error` stays blank for zero-demand weeks, matching the Python MAPE definition.

Create a relationship from `forecast_errors[model]` to `model_metrics[model]` and from `service_indicators[model]` to `model_metrics[model]`, both many-to-one. Keep `weekly_demand` unrelated, or relate it to a date table on `week_start`.

## Measures

```dax
MAE = AVERAGE ( forecast_errors[abs_error] )
RMSE = SQRT ( AVERAGE ( forecast_errors[squared_error] ) )
Bias = AVERAGE ( forecast_errors[error] )
MAPE = AVERAGE ( forecast_errors[abs_pct_error] )
Fill Rate = DIVIDE ( SUM ( service_indicators[served_units] ), SUM ( service_indicators[demand_units] ) )
Stockout Units = SUM ( service_indicators[stockout_units] )
Holding Cost = SUM ( service_indicators[holding_cost] )
```

`AVERAGE` ignores blanks, so `MAPE` excludes zero-demand weeks. Per model, these measures reproduce `model_metrics` exactly. `test_powerbi_export.py` verifies that equality. Do not average `model_metrics[mape]` across models. Recompute from row-level errors instead.

`Fill Rate` divides summed units. It weights each scenario by its demand and avoids an unweighted average of ratios.

## Pages and chart aggregation

### 1. Observed demand

- **Line chart**: axis `week_start`, value `SUM(observed_demand)`, legend `period`. Each week holds one row, so the sum equals the observed value. The colour change marks the train/holdout boundary.
- **Card**: `holdout_start` and `train_weeks` from `model_metrics` (any model; values match).
- **Table**: `period`, `COUNT(week_start)`, `AVERAGE(observed_demand)`, `MIN`, `MAX`, `STDEV.S`. These descriptive statistics aggregate weeks within each period.

### 2. Forecast error (holdout only)

- **Line chart**: axis `week_start`, values `SUM(forecast_errors[forecast])` with legend `model`, plus `observed_demand` from one model. Each model–week holds one row, so the sums equal row values.
- **Clustered bar**: axis `model`, values `MAE`, `RMSE`, `Bias`. Each measure averages the holdout weeks for that model.
- **Line chart**: axis `horizon_step`, value `MAE`, legend `model`. Each point averages one row per model, so it shows error growth by lead step.
- **Matrix**: rows `model`, values `MAPE`, `MAE`, `RMSE`, `Bias`, and `is_champion`. The lowest MAPE wins and MAE breaks ties.

### 3. Service indicators (holdout only)

- **Clustered column**: axis `scenario`, value `Fill Rate`, legend `model`. Each cell contains one simulation row.
- **Clustered column**: axis `model`, values `Stockout Units` and `Holding Cost`, filter `scenario = observed`.
- **Scatter**: x `MAE`, y `Fill Rate`, details `model`, filter `scenario = observed`. The chart relates forecast accuracy to service outcome.

The service scenarios scale observed holdout demand by 1.0, 1.2 and 0.8 while keeping each forecast plan fixed. See the main README for the inventory assumptions.
