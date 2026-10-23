"""Checks for the PowerBI export tables."""
import tempfile
import unittest

import pandas as pd

import forecasting as f
from inventory import compare_inventory
from powerbi_export import TABLES, build_tables, export_powerbi


def make_comparison():
    series = pd.Series([10., 12., 8., 10., 0., 20.],
                       index=pd.date_range("2025-01-06", periods=6, freq="W-MON"))
    train, holdout = series.iloc[:-2], series.iloc[-2:]
    results, metrics = {}, {}
    for name, value in {"SARIMA": 5., "Chronos": 15.}.items():
        prediction = pd.Series(value, index=holdout.index)
        results[name] = f.ForecastResult(train, prediction, prediction - 1, prediction + 1, model_name=name)
        metrics[name] = f.calculate_metrics(holdout, prediction)
    inventory = compare_inventory(holdout, {n: r.forecast for n, r in results.items()},
                                  initial_stock=float(train.mean()))
    return {"results": results, "metrics": metrics, "champion": "Chronos",
            "train": train, "holdout": holdout, "inventory": inventory}


class PowerBIExportTests(unittest.TestCase):
    def test_periods_stay_separate(self):
        tables = build_tables(make_comparison())
        demand = tables["weekly_demand"]
        self.assertEqual(demand["period"].value_counts().to_dict(), {"train": 4, "holdout": 2})
        last_train = demand.loc[demand.period == "train", "week_start"].max()
        self.assertTrue((tables["forecast_errors"]["week_start"] > last_train).all())
        self.assertEqual(set(tables["forecast_errors"]["period"]), {"holdout"})
        self.assertEqual(set(tables["service_indicators"]["period"]), {"holdout"})

    def test_row_errors_reaggregate_to_metrics(self):
        tables = build_tables(make_comparison())
        for model, rows in tables["forecast_errors"].groupby("model"):
            metric = tables["model_metrics"].set_index("model").loc[model]
            self.assertAlmostEqual(rows["abs_error"].mean(), metric["mae"])
            self.assertAlmostEqual(rows["error"].mean(), metric["bias"])
            self.assertAlmostEqual(rows["squared_error"].mean() ** 0.5, metric["rmse"])
            # MAPE skips zero-demand weeks, matching an AVERAGE that ignores blanks.
            self.assertAlmostEqual(rows["abs_pct_error"].mean(), metric["mape"])
        self.assertEqual(tables["model_metrics"]["is_champion"].sum(), 1)

    def test_rejects_overlap_and_misaligned_forecasts(self):
        comparison = make_comparison()
        comparison["train"] = pd.concat([comparison["train"], comparison["holdout"].iloc[:1]])
        with self.assertRaises(ValueError):
            build_tables(comparison)
        comparison = make_comparison()
        comparison["results"]["SARIMA"].forecast.index += pd.DateOffset(weeks=1)
        with self.assertRaises(ValueError):
            build_tables(comparison)

    def test_export_writes_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_powerbi(make_comparison(), tmp)
            self.assertEqual(tuple(paths), TABLES)
            demand = pd.read_csv(paths["weekly_demand"])
            self.assertEqual(demand["week_start"].iloc[0], "2025-01-06")


if __name__ == "__main__":
    unittest.main()
