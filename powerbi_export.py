"""Export a `compare_models` comparison as flat CSV tables for PowerBI.

Every table carries one grain, documented in docs/powerbi/README.md. Training
weeks and holdout weeks never share a row. Forecast error and service tables
contain holdout weeks only, so no chart mixes in-sample fit with evaluation.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = ("weekly_demand", "forecast_errors", "model_metrics", "service_indicators")


def build_tables(comparison):
    """Return the four PowerBI tables as DataFrames keyed by table name."""
    train, holdout = comparison["train"], comparison["holdout"]
    if len(train.index.intersection(holdout.index)) or train.index.max() >= holdout.index.min():
        raise ValueError("Training weeks must end before the holdout starts")

    weekly_demand = pd.concat([
        pd.DataFrame({"week_start": train.index, "observed_demand": train.to_numpy(), "period": "train"}),
        pd.DataFrame({"week_start": holdout.index, "observed_demand": holdout.to_numpy(), "period": "holdout"}),
    ], ignore_index=True)

    error_frames = []
    for model, result in comparison["results"].items():
        if not result.forecast.index.equals(holdout.index):
            raise ValueError(f"{model} forecast dates must match the holdout")
        observed = holdout.to_numpy(dtype=float)
        forecast = result.forecast.to_numpy(dtype=float)
        error = observed - forecast
        with np.errstate(divide="ignore", invalid="ignore"):
            pct_error = np.where(observed > 0, np.abs(error) / observed, np.nan)
        error_frames.append(pd.DataFrame({
            "week_start": holdout.index,
            "model": model,
            "period": "holdout",
            "horizon_step": np.arange(1, len(holdout) + 1),
            "observed_demand": observed,
            "forecast": forecast,
            "lower": result.lower.reindex(holdout.index).to_numpy(dtype=float),
            "upper": result.upper.reindex(holdout.index).to_numpy(dtype=float),
            "error": error,
            "abs_error": np.abs(error),
            "squared_error": error ** 2,
            "abs_pct_error": pct_error,
        }))
    forecast_errors = pd.concat(error_frames, ignore_index=True)

    model_metrics = pd.DataFrame([
        {"model": model, **metrics, "is_champion": model == comparison["champion"],
         "train_weeks": len(train), "holdout_weeks": len(holdout),
         "train_end": train.index.max(), "holdout_start": holdout.index.min()}
        for model, metrics in comparison["metrics"].items()
    ])

    service_indicators = comparison["inventory"].copy()
    service_indicators["period"] = "holdout"
    service_indicators["stockout_rate"] = np.where(
        service_indicators["demand_units"] > 0,
        service_indicators["stockout_units"] / service_indicators["demand_units"], 0.0,
    )
    return {
        "weekly_demand": weekly_demand,
        "forecast_errors": forecast_errors,
        "model_metrics": model_metrics,
        "service_indicators": service_indicators,
    }


def export_powerbi(comparison, out_dir="powerbi_data"):
    """Write each table to `<out_dir>/<name>.csv` with ISO dates; return the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, table in build_tables(comparison).items():
        paths[name] = out / f"{name}.csv"
        table.to_csv(paths[name], index=False, date_format="%Y-%m-%d")
    return paths
