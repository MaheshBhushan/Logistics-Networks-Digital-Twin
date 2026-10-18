"""Fast regression checks for holdout isolation and inventory accounting."""
import ast
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import forecasting as f
from inventory import compare_inventory, simulate_inventory


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.series = pd.Series(
            [10., 12., 8., 10., 11., 9., 100., 200.],
            index=pd.date_range("2025-01-06", periods=8, freq="W-MON"),
        )

    def test_holdout_isolation_refit_and_shared_scenarios(self):
        seen = {name: [] for name in ["Prophet", "SARIMA", "Chronos"]}

        def forecaster(name, value):
            def predict(series, horizon, **kwargs):
                seen[name].append(series.copy())
                index = f.forecast_index(series, horizon)
                prediction = pd.Series(value, index=index)
                return f.ForecastResult(series.copy(), prediction, prediction, prediction,
                                        model_name=name, inference_seconds=0.025)
            return predict

        with patch.object(f, "forecast_prophet", forecaster("Prophet", 0.)), \
             patch.object(f, "forecast_sarima", forecaster("SARIMA", 80.)), \
             patch.object(f, "forecast_chronos", forecaster("Chronos", 150.)):
            champion, comparison = f.compare_models(self.series, horizon=2)

        self.assertEqual(comparison["champion"], "Chronos")
        for name, calls in seen.items():
            pd.testing.assert_series_equal(calls[0], self.series.iloc[:-2])
            self.assertEqual(len(calls), 2 if name == "Chronos" else 1)
            self.assertTrue(comparison["results"][name].forecast.index.equals(self.series.index[-2:]))
        pd.testing.assert_series_equal(seen["Chronos"][1], self.series)
        self.assertGreater(champion.forecast.index[0], self.series.index[-1])
        self.assertAlmostEqual(comparison["metrics"]["Chronos"]["mae"], 50.)
        self.assertEqual(comparison["metrics"]["Chronos"]["inference_seconds"], .025)
        inventory = comparison["inventory"]
        self.assertEqual(len(inventory), 9)
        for scenario in inventory.scenario.unique():
            group = inventory[inventory.scenario == scenario]
            self.assertEqual(group.demand_units.nunique(), 1)
            multiplier = {"observed": 1, "demand_up_20pct": 1.2, "demand_down_20pct": .8}[scenario]
            self.assertAlmostEqual(group.demand_units.iloc[0], 300 * multiplier)
            for name, result in comparison["results"].items():
                expected = simulate_inventory(self.series.iloc[-2:] * multiplier, result.forecast,
                                              initial_stock=self.series.iloc[:-2].mean())
                row = group[group.model == name].iloc[0]
                self.assertAlmostEqual(row.fill_rate, expected["fill_rate"])

    def test_numpy_and_pandas_inputs_keep_weekday(self):
        array = f.as_demand_series(self.series.to_numpy())
        np.testing.assert_array_equal(array.values, self.series.values)
        for series in [array, self.series, self.series.set_axis(self.series.index + pd.Timedelta(days=2))]:
            future = f.forecast_index(series, 2)
            self.assertEqual(future[0], series.index[-1] + pd.Timedelta(weeks=1))
            self.assertEqual(future[0].weekday(), series.index[-1].weekday())

    def test_invalid_input_and_misaligned_metrics_fail(self):
        invalid = [np.ones((2, 2)), np.array([1, np.nan]), np.array([-1, 2]), np.array([1]),
                   self.series.iloc[::-1], self.series.iloc[[0, 2]],
                   self.series.set_axis([self.series.index[0]] * 8), pd.Series([1., 2.])]
        for values in invalid:
            with self.subTest(values=str(values)), self.assertRaises(ValueError):
                f.as_demand_series(values)
        for horizon in [0, -1, 1.5, True, 7, 8]:
            with self.subTest(horizon=horizon), self.assertRaises(ValueError):
                f.compare_models(self.series, horizon=horizon)
        for actual, predicted in [([1, 2], [1]), ([1, np.nan], [1, 2]),
                                  (self.series, self.series.shift(freq="7D"))]:
            with self.assertRaises(ValueError):
                f.calculate_metrics(actual, predicted)
        self.assertEqual(f.calculate_metrics(np.zeros(2), np.zeros(2))["mape"], 0)

    def test_model_failure_is_not_hidden(self):
        with patch.object(f, "forecast_prophet", side_effect=ImportError("missing Prophet")), \
             self.assertRaisesRegex(ImportError, "missing Prophet"):
            f.compare_models(self.series, 2)

    def test_notebook_imports_and_displays_comparison(self):
        notebook = json.loads(Path("Forecast.ipynb").read_text())
        namespace = {}
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                if "!pip" not in source:
                    ast.parse(source)
                if source.startswith("from forecasting import"):
                    exec(source, namespace)  # noqa: S102 - execute this repository's trusted notebook cell.
        self.assertIs(namespace["compare_models"], f.compare_models)
        source = "".join(notebook["cells"][23]["source"])
        with patch.object(f, "forecast_prophet", side_effect=ImportError):
            # Exercise the actual table cell with a small real inventory replay.
            prediction = self.series.iloc[-2:]
            metrics = {**f.calculate_metrics(prediction, prediction),
                       "inference_seconds": .01, "setup_seconds": .1}
            namespace.update(pd=pd, display=lambda value: None, comparison_results={
                "First Mile": {"champion": "Chronos", "metrics": {"Chronos": metrics},
                               "inventory": compare_inventory(prediction, {"Chronos": prediction}, initial_stock=10)}
            })
            exec(source, namespace)  # noqa: S102 - verify the trusted notebook's table generation.
        self.assertEqual(len(namespace["inventory_comparison"]), 3)
        self.assertIn("Inference (ms)", namespace["comparison_table"].columns)


class InventoryTests(unittest.TestCase):
    def test_lost_sales_lead_time_holding_and_conservation(self):
        result = simulate_inventory([10, 10, 10], [99, 20, 0], initial_stock=10)
        self.assertEqual(result["served_units"], 30)
        self.assertEqual(result["stockout_units"], 0)
        self.assertEqual(result["holding_cost"], 1)
        self.assertEqual(result["ending_inventory"], 0)
        self.assertEqual(result["received_units"], 20)
        self.assertEqual(10 + result["received_units"], result["served_units"] + result["ending_inventory"])
        stockout = simulate_inventory([10, 10], [0, 0], initial_stock=5)
        self.assertEqual(stockout["fill_rate"], .25)
        self.assertEqual(stockout["stockout_units"], 15)
        immediate = simulate_inventory([10, 10], [10, 10], initial_stock=0, lead_time_weeks=0)
        self.assertEqual(immediate["fill_rate"], 1)
        self.assertEqual(immediate["received_units"], 20)
        self.assertEqual(simulate_inventory([0, 0], [0, 0], initial_stock=0)["fill_rate"], 1)

    def test_identical_plans_give_identical_outcomes(self):
        plans = {name: np.array([15., 8., 12.]) for name in ["Prophet", "SARIMA", "Chronos"]}
        table = compare_inventory(np.array([10., 15., 20.]), plans, initial_stock=10)
        for _, group in table.groupby("scenario"):
            self.assertTrue((group.drop(columns=["model", "scenario"]).nunique() == 1).all())

    def test_invalid_scenarios_and_inventory_inputs(self):
        for kwargs in [{"initial_stock": -1}, {"initial_stock": 0, "lead_time_weeks": -1},
                       {"initial_stock": 0, "lead_time_weeks": 1.5}, {"initial_stock": 0, "holding_cost": np.nan}]:
            with self.assertRaises(ValueError):
                simulate_inventory([1, 2], [1, 2], **kwargs)
        for actual, planned in [([], []), ([1], [1, 2]), ([np.nan], [1]), ([1], [-1])]:
            with self.assertRaises(ValueError):
                simulate_inventory(actual, planned, initial_stock=0)
        with self.assertRaises(ValueError):
            compare_inventory([1], {"Chronos": [1]}, initial_stock=0, scenarios={"bad": -1})


if __name__ == "__main__":
    unittest.main()
