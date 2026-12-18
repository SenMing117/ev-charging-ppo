import unittest
from pathlib import Path
import numpy as np
from experiment import load, paired, screen
from policy import run, config, methods, design
from station import Env


class Checks(unittest.TestCase):
    def test_events(self):
        m = load(Path(__file__).with_name("synthetic.csv"), [], False)
        scores, _, _ = run(m, None, None)
        self.assertAlmostEqual(scores["peak"], 240.0)
        # At 95% efficiency, the two short sessions receive at most 114 kW each.
        self.assertAlmostEqual(
            scores["gap"], (12 - 114 * 340 / 3600) + (11 - 114 * 300 / 3600)
        )
        env = Env(m)
        env.obs(0)
        mask, cost = env.step(0, np.zeros(29))
        self.assertEqual(mask[15:].sum(), 1)
        self.assertEqual(cost[0], 120)

    def test_reference(self):
        v = np.zeros((14, 4))
        # Delivering 28.5 kWh in half an hour requires 60 kW at the charger.
        v[0] = [1, 28.5 / 120, 0.5, 0]
        s = np.zeros(7)
        s[4] = 1 / 14
        _, b = design(v, s, methods["reference"])
        self.assertAlmostEqual(np.expm1(b[1]), 60)
        x, h = design(v, s, methods["proposed"])
        np.testing.assert_allclose((h - b)[[0, 1, 15]], [-1 / 28, -0.125, -0.25])
        self.assertEqual(x.size, 123)
        for items in config["rounds"].values():
            for spec in items:
                self.assertEqual(design(v, s, spec)[1].size, 29)

    def test_stats(self):
        a = np.ones((5, 8, 2))
        mean, interval = paired(a, a * 0)
        np.testing.assert_allclose(interval, [[1, 8], [1, 8]])
        self.assertEqual(screen({"a": [10, 10], "b": [3, 11], "c": [8, 8]}, "a"), "c")


if __name__ == "__main__":
    unittest.main()
