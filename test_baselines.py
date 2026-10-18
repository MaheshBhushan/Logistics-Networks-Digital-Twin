"""CPU integration check; requires the public Chronos checkpoint in the HF cache."""
import os

# Keep reruns independent of Hugging Face availability after the initial download.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import unittest

import numpy as np
import pandas as pd
import torch

import forecasting as f


class RealBaselineTests(unittest.TestCase):
    def test_three_real_baselines_on_repository_holdout(self):
        torch.set_num_threads(1)
        raw = pd.read_csv("supply_chain_deliveries.csv", usecols=["WorkDate", "BusinessType", "NumberOfPieces"])
        raw["WorkDate"] = pd.to_datetime(raw["WorkDate"], format="%m/%d/%Y")
        raw = raw[raw.BusinessType == "First Mile"]
        raw["Week"] = raw.WorkDate.dt.to_period("W").dt.start_time
        # A short slice keeps this integration check under 30 seconds on CPU.
        series = raw.groupby("Week").NumberOfPieces.sum().asfreq("W-MON", fill_value=0).iloc[:44]
        self.assertEqual(len(series), 44)
        champion, comparison = f.compare_models(series, horizon=4, sarima_trials=1)
        self.assertEqual(set(comparison["results"]), {"Prophet", "SARIMA", "Chronos"})
        self.assertTrue(champion.forecast.index.min() > series.index.max())
        self.assertEqual(len(comparison["inventory"]), 9)
        for name, result in comparison["results"].items():
            self.assertTrue(result.forecast.index.equals(series.index[-4:]))
            self.assertTrue(np.isfinite(result.forecast).all())
            self.assertTrue((result.forecast >= 0).all())
            self.assertGreater(result.inference_seconds, 0)
            self.assertGreaterEqual(result.setup_seconds, 0)
            self.assertTrue(np.isfinite(comparison["metrics"][name]["mae"]))
        chronos = comparison["results"]["Chronos"]
        self.assertTrue(chronos.fitted.empty)
        numpy_result = f.forecast_chronos(series.iloc[:-4].to_numpy(), horizon=4)
        np.testing.assert_allclose(numpy_result.forecast, chronos.forecast)
        self.assertTrue((chronos.lower <= chronos.forecast).all())
        self.assertTrue((chronos.upper >= chronos.forecast).all())


if __name__ == "__main__":
    unittest.main()
