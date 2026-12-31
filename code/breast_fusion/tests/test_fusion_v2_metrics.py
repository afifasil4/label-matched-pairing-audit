"""Test of src/evaluation/fusion_v2_metrics.py with fixed expected outputs.

Each expected value is derived by hand from a tiny synthetic input (the derivation is in each test's comment), so the test
needs no unreleased code and no data. Run from code/breast_fusion/ with the environment's own interpreter:
    <venv>/Scripts/python.exe -m unittest tests.test_fusion_v2_metrics
Expected result: "Ran 8 tests" and "OK", with no skipped tests. Passing it shows only that the six functions compute these
hand-derived values; it says nothing about reproducing any reported result.
"""
import unittest

import numpy as np

from src.evaluation.fusion_v2_metrics import aurc, bootstrap_auroc_ci, brier_score, ece_full, net_benefit, risk_coverage_curve

TOL = 1e-12


class TestFusionV2Metrics(unittest.TestCase):
    def test_brier_score(self):
        # squared errors 0.01, 0.04, 0.16, 0.09 -> mean 0.30 / 4 = 0.075
        self.assertAlmostEqual(brier_score([0, 1, 1, 0], [0.1, 0.8, 0.6, 0.3]), 0.075, delta=TOL)

    def test_ece_full(self):
        # conf = max(s, 1-s) = [0.95, 0.75]; predictions [1, 0] are both correct; with 10 bins each value is alone in
        # its bin (0.95 in (0.9, 1.0], 0.75 in (0.7, 0.8]) -> 0.5*|1-0.95| + 0.5*|1-0.75| = 0.025 + 0.125 = 0.15
        self.assertAlmostEqual(ece_full([1, 0], [0.95, 0.25], n_bins=10), 0.15, delta=TOL)

    def test_risk_coverage_curve(self):
        # already ordered by uncertainty; predictions at 0.5 are [1, 1, 0] vs labels [1, 0, 1] -> errors [0, 1, 1]
        # running error rates: 0/1, 1/2, 2/3 at coverages 1/3, 2/3, 1
        cov, risk = risk_coverage_curve([1, 0, 1], [0.9, 0.6, 0.2], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(cov, [1 / 3, 2 / 3, 1.0], rtol=0, atol=TOL)
        np.testing.assert_allclose(risk, [0.0, 0.5, 2 / 3], rtol=0, atol=TOL)

    def test_risk_coverage_orders_by_uncertainty(self):
        # same cases presented in reverse order with reversed uncertainties -> identical curve
        cov, risk = risk_coverage_curve([1, 0, 1], [0.2, 0.6, 0.9], [0.3, 0.2, 0.1])
        np.testing.assert_allclose(risk, [0.0, 0.5, 2 / 3], rtol=0, atol=TOL)

    def test_aurc(self):
        # trapezoid over the curve above: (1/3)*((0+1/2)/2 + (1/2+2/3)/2) = (1/3)*(1/4 + 7/12) = 5/18
        self.assertAlmostEqual(aurc([1, 0, 1], [0.9, 0.6, 0.2], [0.1, 0.2, 0.3]), 5 / 18, delta=TOL)

    def test_net_benefit(self):
        # labels [1,0,1,0], scores [0.9,0.6,0.4,0.1], prevalence 0.5, n = 4
        # pt = 0.5: predicted [1,1,0,0] -> TP 1, FP 1, w = 1 -> 1/4 - 1/4 = 0; treat-all 0.5 - 0.5 = 0
        # pt = 0.25: predicted [1,1,1,0] -> TP 2, FP 1, w = 1/3 -> 2/4 - (1/4)(1/3) = 5/12; treat-all 0.5 - 0.5/3 = 1/3
        th, nb, nb_all = net_benefit([1, 0, 1, 0], [0.9, 0.6, 0.4, 0.1], thresholds=[0.5, 0.25])
        np.testing.assert_allclose(nb, [0.0, 5 / 12], rtol=0, atol=TOL)
        np.testing.assert_allclose(nb_all, [0.0, 1 / 3], rtol=0, atol=TOL)

    def test_bootstrap_auroc_ci_separated(self):
        # perfectly separated classes: every stratified resample has AUROC 1 -> (1, 1, 1)
        self.assertEqual(bootstrap_auroc_ci([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n_boot=50), (1.0, 1.0, 1.0))

    def test_bootstrap_auroc_ci_tie(self):
        # one case per class with equal scores: AUROC 0.5 in the sample and in every resample -> (0.5, 0.5, 0.5)
        self.assertEqual(bootstrap_auroc_ci([0, 1], [0.5, 0.5], n_boot=50), (0.5, 0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
