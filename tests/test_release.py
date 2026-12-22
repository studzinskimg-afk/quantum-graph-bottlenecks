"""Small, offline tests for the tutorial and release checks. Run from the repository root."""

import copy
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys
import unittest

import numpy as np

import reproduce
from examples import bottleneck as model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "numerics"))
from verify_sharp import verify


class FirstExperiment(unittest.TestCase):
    def test_equal_scores_and_opposite_predictions(self):
        for sign in (-1, 1):
            rho = (model.I4 + sign * model.ZX) / 4
            np.testing.assert_allclose(
                model.measure(rho), [0.5, 0.5, sign, (1 - sign) / 2, -sign / 2], atol=1e-14
            )
            for bit in (0, 1):
                np.testing.assert_allclose(
                    model.reset(rho, bit), np.kron(np.diag([1 - bit, bit]), model.I2 / 2)
                )

    def test_probabilities_and_shift_rule(self):
        for ci in (0, 0.1, 0.5, 0.8, 1):
            for cj in (0, 0.25, 0.5, 0.9, 1):
                rho = model.encode(ci, cj)
                a, b = cj - 0.5, (2 * ci - 1) * np.sqrt(cj * (1 - cj))
                for theta in (-1.0, 0, np.pi / 6, np.pi / 2, np.pi):
                    self.assertAlmostEqual(
                        model.q_j(rho, theta), 0.5 + a * np.cos(theta) + b * np.sin(theta)
                    )
                    self.assertAlmostEqual(
                        model.derivative(rho, theta), b * np.cos(theta) - a * np.sin(theta)
                    )


class Reproduction(unittest.TestCase):
    def test_certificate_and_invalid_weight(self):
        cert = json.loads((ROOT / "numerics/cert.json").read_text())["9"]
        self.assertEqual(Fraction(verify(cert)["upper"]), Fraction(5, 6))
        bad = copy.deepcopy(cert)
        bad["c"][0] = -1
        with self.assertRaises(AssertionError):
            verify(bad)

    def test_exact_large_caps(self):
        with (ROOT / "reference/figures/fig5b_bounds.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(
            [
                next(int(r["m"]) for r in rows if r[key] == "1")
                for key in ("joint_below_record", "separate_below_record")
            ],
            [14, 33],
        )
        cap = reproduce.cell(rows[-1]["separate_cap"])
        self.assertIs(type(cap), int)
        with self.assertRaises(ValueError):
            reproduce.compare(cap, cap + 1, "altered cap")

    def test_incomplete_or_corrupt_data(self):
        for wrong in (True, 1.0, 0):
            with self.assertRaises(ValueError):
                reproduce.compare(1, wrong, "wrong integer")
        for changed in ([], [0.1], [float("nan")]):
            with self.assertRaises(ValueError):
                reproduce.compare([0.0], changed, "damaged sample")


if __name__ == "__main__":
    unittest.main()
