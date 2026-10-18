"""Replay fixed demand scenarios against forecast-driven weekly inventory plans."""
from numbers import Integral

import numpy as np
import pandas as pd
import simpy

DEFAULT_SCENARIOS = {"observed": 1.0, "demand_up_20pct": 1.2, "demand_down_20pct": 0.8}


def simulate_inventory(actual, planned, *, initial_stock, lead_time_weeks=1,
                       holding_cost=0.10):
    """Use lost sales, weekly ordering, and receipts before each week's demand.

    Each week's forecast is ordered a fixed lead time before its target week.
    Initial stock covers the first lead-time window. Remaining forecasts arrive
    in their target week. No orders use demand from beyond the forecast horizon.
    Holding cost accrues on end-of-week stock. Demand and stock use piece units.
    """
    actual = np.asarray(actual, dtype=float)
    planned = np.asarray(planned, dtype=float)
    if actual.ndim != 1 or not len(actual) or actual.shape != planned.shape:
        raise ValueError("Demand and plan must be equal non-empty vectors")
    if not np.isfinite(actual).all() or not np.isfinite(planned).all() or (actual < 0).any() or (planned < 0).any():
        raise ValueError("Demand and plan must be finite and non-negative")
    if isinstance(lead_time_weeks, bool) or not isinstance(lead_time_weeks, Integral) or lead_time_weeks < 0:
        raise ValueError("Lead time must be a non-negative integer")
    if not np.isfinite([initial_stock, holding_cost]).all() or min(initial_stock, holding_cost) < 0:
        raise ValueError("Initial stock and holding cost must be finite and non-negative")

    env = simpy.Environment()
    inventory = simpy.Container(env, init=float(initial_stock))
    totals = {"served_units": 0.0, "stockout_units": 0.0, "holding_cost": 0.0,
              "received_units": 0.0}

    def weeks():
        for week, demand in enumerate(actual):
            if week >= lead_time_weeks:
                receipt = planned[week]
                if receipt > 0:
                    yield inventory.put(float(receipt))
                    totals["received_units"] += float(receipt)
            served = min(float(demand), inventory.level)
            if served > 0:
                yield inventory.get(served)
            totals["served_units"] += served
            totals["stockout_units"] += float(demand) - served
            totals["holding_cost"] += inventory.level * holding_cost
            yield env.timeout(1)

    env.process(weeks())
    env.run()
    total_demand = float(actual.sum())
    return {
        **totals,
        "demand_units": total_demand,
        "fill_rate": totals["served_units"] / total_demand if total_demand else 1.0,
        "ending_inventory": float(inventory.level),
    }


def compare_inventory(actual, forecasts, *, initial_stock, scenarios=None,
                      lead_time_weeks=1, holding_cost=0.10):
    """Vary observed demand only; share stock, lead time, costs and plans."""
    scenarios = DEFAULT_SCENARIOS if scenarios is None else scenarios
    rows = []
    for scenario, multiplier in scenarios.items():
        if not np.isfinite(multiplier) or multiplier < 0:
            raise ValueError("Scenario multipliers must be finite and non-negative")
        for model, forecast in forecasts.items():
            if isinstance(actual, pd.Series) and isinstance(forecast, pd.Series) and not actual.index.equals(forecast.index):
                raise ValueError("Inventory demand and forecast dates must match")
            metrics = simulate_inventory(
                np.asarray(actual) * multiplier, forecast, initial_stock=initial_stock,
                lead_time_weeks=lead_time_weeks, holding_cost=holding_cost,
            )
            rows.append({"scenario": scenario, "model": model, **metrics})
    return pd.DataFrame(rows)
