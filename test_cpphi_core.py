import unittest

import numpy as np
import pandas as pd

from cpphi_core import find_segments, engineer_features


class CPPHICoreTests(unittest.TestCase):
    def test_segment_duration_rule(self):
        self.assertEqual(find_segments([False, True, True, True, True, False], 4), [(1, 4)])
        self.assertEqual(find_segments([False, True, True, True, False], 4), [])

    def test_feature_engineering(self):
        n = 24
        t = pd.date_range("2019-01-01", periods=n, freq="15min")
        frame = pd.DataFrame({
            "time": t, "ws_hub": np.linspace(5, 10, n), "wd_hub": 180,
            "ws_10": 4.0, "ws_30": 4.8, "ws_50": 5.4, "ws_70": 5.8,
            "wd_10": 175, "wd_30": 178, "wd_50": 181, "wd_70": 184,
            "temp_c": 20, "pressure_hpa": 1013, "power_mw": 10,
        })
        out = engineer_features(frame)
        for col in ("rho", "alpha", "ti_star", "c_star", "inflow_score"):
            self.assertIn(col, out)
        self.assertEqual(len(out), n)


if __name__ == "__main__":
    unittest.main()
