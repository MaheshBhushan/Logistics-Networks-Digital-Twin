"""Weekly forecasting baselines and chronological holdout evaluation."""
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from numbers import Integral
from time import perf_counter

import numpy as np
import pandas as pd

from inventory import compare_inventory


def as_demand_series(values):
    """Accept a weekly Pandas Series or a one-dimensional NumPy demand array.

    Arrays use a synthetic Monday index. Dated Series must contain ordered,
    unique, contiguous weeks; callers must explicitly aggregate/fill gaps.
    """
    if isinstance(values, pd.Series):
        series = values.astype(float).copy()
        if not isinstance(series.index, pd.DatetimeIndex):
            raise ValueError("Pandas input requires a weekly DatetimeIndex")  # noqa: TRY004
    else:
        array = np.asarray(values, dtype=float)
        if array.ndim != 1:
            raise ValueError("Demand must be one-dimensional")
        series = pd.Series(array, index=pd.date_range("2000-01-03", periods=len(array), freq="W-MON"))
    if len(series) < 2 or not np.isfinite(series.to_numpy()).all() or (series < 0).any():
        raise ValueError("Demand requires at least two finite, non-negative observations")
    if series.index.hasnans or not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError("Demand dates must be unique and increasing")
    if not (series.index[1:] == series.index[:-1] + pd.DateOffset(weeks=1)).all():
        raise ValueError("Demand dates must be contiguous weeks")
    return series


def forecast_index(series, horizon):
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError("Forecast horizon must be a positive integer")
    return pd.date_range(series.index[-1] + pd.DateOffset(weeks=1), periods=horizon, freq=pd.DateOffset(weeks=1))


# =============================================================================
# FORECAST RESULT DATACLASS
# =============================================================================

@dataclass
class ForecastResult:
    """Container for forecast results."""
    fitted: pd.Series
    forecast: pd.Series
    lower: pd.Series
    upper: pd.Series
    model_name: str = "Unknown"
    metrics: dict = field(default_factory=dict)
    inference_seconds: float = 0.0
    setup_seconds: float = 0.0

# =============================================================================
# PROPHET FORECASTING
# =============================================================================

def forecast_prophet(demand_series: pd.Series | np.ndarray, horizon: int = 12) -> ForecastResult:
    """
    Forecast using Facebook Prophet.
    
    Args:
        demand_series: Historical demand with datetime index
        horizon: Weeks to forecast
        
    Returns:
        ForecastResult with fitted values and predictions
    """
    from prophet import Prophet

    demand_series = as_demand_series(demand_series)
    forecast_idx = forecast_index(demand_series, horizon)
    setup_start = perf_counter()
    
    # Prepare data for Prophet
    prophet_df = pd.DataFrame({
        'ds': demand_series.index,
        'y': demand_series.values
    })
    
    # Initialize and fit model
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,  # Already weekly data
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_mode='multiplicative'
    )
    
    # Add monthly seasonality
    model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
    
    # Suppress Prophet output
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(prophet_df, seed=42)
    
    # Create future dataframe
    future = pd.DataFrame({'ds': forecast_idx})
    setup_seconds = perf_counter() - setup_start
    inference_start = perf_counter()
    forecast = model.predict(future)
    inference_seconds = perf_counter() - inference_start
    fitted_values = model.predict(prophet_df)['yhat'].to_numpy()
    
    # Extract results
    fitted = pd.Series(
        fitted_values,
        index=demand_series.index
    )
    
    
    forecast_values = pd.Series(
        forecast['yhat'].values[-horizon:],
        index=forecast_idx
    )
    
    lower = pd.Series(
        forecast['yhat_lower'].values[-horizon:],
        index=forecast_idx
    )
    
    upper = pd.Series(
        forecast['yhat_upper'].values[-horizon:],
        index=forecast_idx
    )
    
    # Ensure non-negative
    fitted = fitted.clip(lower=0)
    forecast_values = forecast_values.clip(lower=0)
    lower = lower.clip(lower=0)
    upper = upper.clip(lower=0)
    
    return ForecastResult(
        fitted=fitted,
        forecast=forecast_values,
        lower=lower,
        upper=upper,
        model_name="Prophet",
        inference_seconds=inference_seconds,
        setup_seconds=setup_seconds
    )

# =============================================================================
# SARIMA FORECASTING WITH OPTUNA
# =============================================================================

def forecast_sarima(demand_series: pd.Series | np.ndarray, horizon: int = 12, 
                    n_trials: int = 20) -> ForecastResult:
    """
    Forecast using SARIMA with Optuna hyperparameter optimization.
    
    Args:
        demand_series: Historical demand with datetime index
        horizon: Weeks to forecast
        n_trials: Number of Optuna optimization trials
        
    Returns:
        ForecastResult with fitted values and predictions
    """
    import optuna
    from optuna.samplers import TPESampler
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    demand_series = as_demand_series(demand_series)
    forecast_idx = forecast_index(demand_series, horizon)
    setup_start = perf_counter()
    
    # Determine seasonal period based on data length
    n = len(demand_series)
    if n >= 104:  # 2+ years
        seasonal_period = 52  # Annual seasonality
    elif n >= 24:
        seasonal_period = 12  # Quarterly
    else:
        seasonal_period = 4   # Monthly
    
    data = demand_series.values.astype(float)
    
    def objective(trial):
        """Optuna objective function for SARIMA."""
        p = trial.suggest_int('p', 0, 2)
        d = trial.suggest_int('d', 0, 1)
        q = trial.suggest_int('q', 0, 2)
        P = trial.suggest_int('P', 0, 1)
        D = trial.suggest_int('D', 0, 1)
        Q = trial.suggest_int('Q', 0, 1)
        
        try:
            model = SARIMAX(
                data,
                order=(p, d, q),
                seasonal_order=(P, D, Q, seasonal_period),
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            result = model.fit(disp=False, maxiter=100)
            return result.aic
        except (ValueError, np.linalg.LinAlgError):
            return float('inf')
    
    # Run optimization
    study = optuna.create_study(direction='minimize', sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    # Get best parameters
    best = study.best_params
    best_order = (best['p'], best['d'], best['q'])
    best_seasonal = (best['P'], best['D'], best['Q'], seasonal_period)
    
    print(f"  Best SARIMA: order={best_order}, seasonal={best_seasonal}")
    
    # Fit final model
    model = SARIMAX(
        data,
        order=best_order,
        seasonal_order=best_seasonal,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    result = model.fit(disp=False)
    
    # Get fitted values
    fitted = pd.Series(result.fittedvalues, index=demand_series.index)
    
    # Forecast
    setup_seconds = perf_counter() - setup_start
    inference_start = perf_counter()
    forecast_result = result.get_forecast(steps=horizon)
    inference_seconds = perf_counter() - inference_start
    
    # Extract predicted mean - handle both Series and ndarray
    pred_mean = forecast_result.predicted_mean
    if hasattr(pred_mean, 'values'):
        pred_mean = pred_mean.values
    forecast_values = pd.Series(np.asarray(pred_mean).flatten(), index=forecast_idx)
    
    # Extract confidence intervals - handle both DataFrame and ndarray
    conf_int = forecast_result.conf_int()
    if hasattr(conf_int, 'iloc'):
        # It's a DataFrame
        lower_vals = conf_int.iloc[:, 0].values
        upper_vals = conf_int.iloc[:, 1].values
    else:
        # It's a numpy array
        conf_int = np.asarray(conf_int)
        lower_vals = conf_int[:, 0]
        upper_vals = conf_int[:, 1]
    
    lower = pd.Series(lower_vals.flatten(), index=forecast_idx)
    upper = pd.Series(upper_vals.flatten(), index=forecast_idx)
    
    # Ensure non-negative
    fitted = fitted.clip(lower=0)
    forecast_values = forecast_values.clip(lower=0)
    lower = lower.clip(lower=0)
    upper = upper.clip(lower=0)
    
    model_name = f"SARIMA{best_order}x{best_seasonal[:3]}[{seasonal_period}]"
    
    return ForecastResult(
        fitted=fitted,
        forecast=forecast_values,
        lower=lower,
        upper=upper,
        model_name=model_name,
        inference_seconds=inference_seconds,
        setup_seconds=setup_seconds
    )


# =============================================================================
# FORECAST ACCURACY METRICS
# =============================================================================

def calculate_metrics(actual: pd.Series, fitted: pd.Series) -> dict[str, float]:
    """
    Calculate forecast accuracy metrics.
    
    Returns:
        Dict with MAPE, RMSE, MAE, Bias
    """
    actual_arr = np.asarray(actual, dtype=float)
    fitted_arr = np.asarray(fitted, dtype=float)
    if actual_arr.ndim != 1 or actual_arr.shape != fitted_arr.shape or not len(actual_arr):
        raise ValueError("Actual and predicted values must be equal non-empty vectors")
    if not np.isfinite(actual_arr).all() or not np.isfinite(fitted_arr).all():
        raise ValueError("Metrics require finite actual and predicted values")
    if isinstance(actual, pd.Series) and isinstance(fitted, pd.Series) and not actual.index.equals(fitted.index):
        raise ValueError("Actual and predicted dates must match")

    errors = actual_arr - fitted_arr
    
    # MAPE (avoid division by zero)
    non_zero = actual_arr > 0
    if non_zero.sum() > 0:
        mape = np.mean(np.abs(errors[non_zero] / actual_arr[non_zero]))
    else:
        mape = 0.0 if np.all(errors == 0) else float("inf")
    
    # RMSE
    rmse = np.sqrt(np.mean(errors**2))
    
    # MAE
    mae = np.mean(np.abs(errors))
    
    # Bias
    bias = np.mean(errors)
    
    return {
        'mape': float(mape),
        'rmse': float(rmse),
        'mae': float(mae),
        'bias': float(bias)
    }


def get_mape_rating(mape: float) -> str:
    """Get qualitative rating for MAPE value."""
    if mape <= 0.15:
        return "Excellent"
    elif mape <= 0.25:
        return "Good"
    elif mape <= 0.40:
        return "Fair"
    else:
        return "Poor"


@lru_cache(maxsize=1)
def load_chronos():
    """Load the public pretrained CPU baseline once; never fit on local data."""
    import torch
    from chronos import ChronosBoltPipeline

    return ChronosBoltPipeline.from_pretrained(
        "amazon/chronos-bolt-tiny", device_map="cpu", dtype=torch.float32,
    )


def forecast_chronos(demand_series, horizon=12):
    """Return pretrained median demand and the 10th/90th quantiles (80% band)."""
    import torch

    series = as_demand_series(demand_series)
    index = forecast_index(series, horizon)
    setup_start = perf_counter()
    pipeline = load_chronos()
    context = torch.tensor(series.to_numpy(), dtype=torch.float32)
    setup_seconds = perf_counter() - setup_start
    inference_start = perf_counter()
    with torch.inference_mode():
        quantiles = pipeline.predict(context, prediction_length=horizon).cpu().numpy()
    inference_seconds = perf_counter() - inference_start
    if quantiles.shape != (1, len(pipeline.quantiles), horizon) or not np.isfinite(quantiles).all():
        raise ValueError("Chronos returned invalid forecast quantiles")
    quantiles = np.maximum(quantiles[0], 0)
    return ForecastResult(
        fitted=pd.Series(dtype=float),  # A pretrained baseline has no local in-sample fit.
        forecast=pd.Series(quantiles[pipeline.quantiles.index(0.5)], index=index),
        lower=pd.Series(quantiles[pipeline.quantiles.index(0.1)], index=index),
        upper=pd.Series(quantiles[pipeline.quantiles.index(0.9)], index=index),
        model_name="Chronos-Bolt Tiny",
        inference_seconds=inference_seconds,
        setup_seconds=setup_seconds,
    )


def compare_models(demand_series, horizon=12, *, sarima_trials=20):
    """Score all baselines on the last `horizon` weeks, then refit the winner.

    Tuning and initial inventory use training observations only. The returned
    champion forecasts beyond the complete history; comparison['results'] holds
    the untouched holdout predictions used for errors and inventory outcomes.
    Missing models or invalid predictions raise an error instead of silently
    reducing the comparison. Timings are single CPU calls without warmup.
    """
    series = as_demand_series(demand_series)
    forecast_index(series, horizon)
    if len(series) - horizon < 2:
        raise ValueError("Holdout must leave at least two training weeks")
    train, holdout = series.iloc[:-horizon], series.iloc[-horizon:]
    forecasters = {
        "Prophet": forecast_prophet,
        "SARIMA": lambda data, steps: forecast_sarima(data, steps, n_trials=sarima_trials),
        "Chronos": forecast_chronos,
    }
    results, metrics = {}, {}
    for name, forecaster in forecasters.items():
        print(f"  Evaluating {name} on {len(holdout)} holdout weeks...", flush=True)
        result = forecaster(train.copy(), horizon)
        errors = calculate_metrics(holdout, result.forecast)
        result.metrics = {
            **errors,
            "inference_seconds": result.inference_seconds,
            "setup_seconds": result.setup_seconds,
        }
        results[name], metrics[name] = result, result.metrics
    # MAE breaks undefined/infinite MAPE ties for all-zero holdouts.
    champion_name = min(metrics, key=lambda name: (metrics[name]["mape"], metrics[name]["mae"]))
    inventory = compare_inventory(
        holdout, {name: result.forecast for name, result in results.items()},
        initial_stock=float(train.mean()),
    )
    champion = forecasters[champion_name](series.copy(), horizon)
    champion.metrics = metrics[champion_name].copy()
    return champion, {
        "results": results,
        "metrics": metrics,
        "champion": champion_name,
        "train": train,
        "holdout": holdout,
        "inventory": inventory,
    }
