import math
import unittest

import torch
from torch import Tensor

from worldmodels.calibration import (
    auroc,
    cluster_bootstrap_ci,
    coverage_gap,
    expected_calibration_error,
    gaussian_nll,
    interval_coverage,
    pearson_correlation,
    reliability_bins,
    reliability_diagnostics,
    select_stop_threshold,
    variance_calibration_slope,
)


class CalibrationTests(unittest.TestCase):
    def test_pearson_correlation(self) -> None:
        target = torch.tensor([2.0, 4.0, 6.0, 8.0])
        prediction = torch.tensor([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(pearson_correlation(prediction, target), 1.0)

    def test_auroc_with_ties(self) -> None:
        scores = torch.tensor([0.5, 0.5, 0.1, 0.2])
        labels = torch.tensor([1.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(auroc(scores, labels), 0.625)

    def test_quantile_threshold(self) -> None:
        uncertainty = torch.tensor([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(select_stop_threshold(uncertainty, quantile=0.5), 2.5)

    def test_quantile_threshold_validates_quantile(self) -> None:
        uncertainty = torch.tensor([1.0, 2.0, 3.0, 4.0])
        for quantile in (-0.1, 1.1, math.nan):
            with (
                self.subTest(quantile=quantile),
                self.assertRaisesRegex(ValueError, "quantile"),
            ):
                select_stop_threshold(uncertainty, quantile=quantile)


class GaussianMetricTests(unittest.TestCase):
    def test_gaussian_nll_matches_hand_computed_values(self) -> None:
        target = torch.tensor([0.0, 2.0], dtype=torch.float64)
        mu = torch.zeros(2, dtype=torch.float64)
        log_var = torch.tensor([0.0, math.log(4.0)], dtype=torch.float64)
        expected = torch.tensor(
            [
                0.5 * math.log(2.0 * math.pi),
                0.5 * (math.log(2.0 * math.pi) + math.log(4.0) + 1.0),
            ],
            dtype=torch.float64,
        )

        elementwise = gaussian_nll(target, mu, log_var, reduction="none")
        torch.testing.assert_close(elementwise, expected)
        self.assertAlmostEqual(
            float(gaussian_nll(target, mu, log_var)), 1.5155121234846453
        )
        self.assertAlmostEqual(
            float(gaussian_nll(target, mu, log_var, reduction="sum")),
            float(expected.sum()),
        )

    def test_gaussian_nll_preserves_gradients(self) -> None:
        mu = torch.tensor([2.0], requires_grad=True)
        log_var = torch.zeros(1, requires_grad=True)
        gaussian_nll(torch.zeros(1), mu, log_var).backward()
        self.assertAlmostEqual(float(mu.grad), 2.0)
        self.assertAlmostEqual(float(log_var.grad), -1.5)

    def test_gaussian_nll_validates_inputs(self) -> None:
        valid = torch.zeros(2)
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            gaussian_nll(torch.zeros(3), valid, valid)
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            gaussian_nll(torch.empty(0), torch.empty(0), torch.empty(0))
        with self.assertRaisesRegex(ValueError, "target.*finite"):
            gaussian_nll(torch.tensor([math.nan, 0.0]), valid, valid)
        with self.assertRaisesRegex(ValueError, "mu.*finite"):
            gaussian_nll(valid, torch.tensor([math.inf, 0.0]), valid)
        with self.assertRaisesRegex(ValueError, "log_var.*finite"):
            gaussian_nll(valid, valid, torch.tensor([0.0, -math.inf]))
        with self.assertRaisesRegex(ValueError, "reduction"):
            gaussian_nll(valid, valid, valid, reduction="average")

    def test_reliability_bins_and_ece_match_hand_computed_values(self) -> None:
        predicted_variance = torch.tensor([1.0, 1.0, 4.0, 4.0])
        squared_error = torch.tensor([0.0, 1.0, 1.0, 9.0])
        bins = reliability_bins(predicted_variance, squared_error, n_bins=2)

        torch.testing.assert_close(bins["lower"], torch.tensor([1.0, 2.5]))
        torch.testing.assert_close(bins["upper"], torch.tensor([2.5, 4.0]))
        self.assertTrue(
            torch.equal(bins["count"], torch.tensor([2, 2], dtype=torch.long))
        )
        torch.testing.assert_close(bins["mean_variance"], torch.tensor([1.0, 4.0]))
        torch.testing.assert_close(bins["mean_squared_error"], torch.tensor([0.5, 5.0]))
        ece = expected_calibration_error(predicted_variance, squared_error, n_bins=2)
        self.assertEqual(ece.shape, ())
        self.assertAlmostEqual(float(ece), 0.75)

    def test_reliability_bins_handle_empty_bins_and_boundaries(self) -> None:
        bins = reliability_bins(
            torch.tensor([1.0, 1.0, 1.0, 4.0]),
            torch.tensor([1.0, 1.0, 1.0, 4.0]),
            n_bins=4,
        )
        self.assertTrue(
            torch.equal(bins["count"], torch.tensor([3, 0, 0, 1], dtype=torch.long))
        )
        torch.testing.assert_close(
            bins["mean_squared_error"], torch.tensor([1.0, 0.0, 0.0, 4.0])
        )
        self.assertEqual(
            float(
                expected_calibration_error(
                    torch.tensor([1.0, 1.0, 1.0, 4.0]),
                    torch.tensor([1.0, 1.0, 1.0, 4.0]),
                    n_bins=4,
                )
            ),
            0.0,
        )

        boundary_bins = reliability_bins(
            torch.tensor([0.0, 1.0, 2.0, 3.0]),
            torch.zeros(4),
            n_bins=3,
        )
        self.assertTrue(
            torch.equal(
                boundary_bins["count"], torch.tensor([1, 1, 2], dtype=torch.long)
            )
        )

    def test_reliability_bins_validate_inputs(self) -> None:
        variance = torch.ones(2)
        error = torch.ones(2)
        for n_bins in (0, -1, 1.5, True):
            with (
                self.subTest(n_bins=n_bins),
                self.assertRaisesRegex(ValueError, "n_bins"),
            ):
                reliability_bins(variance, error, n_bins=n_bins)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            reliability_bins(torch.tensor([-1.0, 1.0]), error)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            reliability_bins(variance, torch.tensor([-1.0, 1.0]))
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            reliability_bins(torch.ones(3), error)
        with self.assertRaisesRegex(ValueError, "finite"):
            reliability_bins(torch.tensor([math.nan, 1.0]), error)

    def test_interval_coverage_matches_hand_computed_values(self) -> None:
        target = torch.tensor([0.0, 1.0, 2.0])
        coverage = interval_coverage(
            target,
            torch.zeros(3),
            torch.zeros(3),
            z_levels=[0.5, 1.0, 2.0],
        )
        torch.testing.assert_close(coverage, torch.tensor([1.0 / 3.0, 2.0 / 3.0, 1.0]))
        self.assertEqual(
            interval_coverage(target, torch.zeros(3), torch.zeros(3)).shape, (2,)
        )
        self.assertEqual(
            interval_coverage(
                target, torch.zeros(3), torch.zeros(3), z_levels=1.0
            ).shape,
            (1,),
        )

    def test_interval_coverage_validates_z_levels(self) -> None:
        target = torch.zeros(2)
        for levels in ([], [[1.0, 2.0]], [math.nan], [math.inf], [0.0], [-1.0]):
            with (
                self.subTest(levels=levels),
                self.assertRaisesRegex(ValueError, "z_levels"),
            ):
                interval_coverage(target, target, target, z_levels=levels)


class ReliabilityDiagnosticTests(unittest.TestCase):
    def test_coverage_gap_compares_empirical_and_nominal_coverage(self) -> None:
        levels = (1.0, 1.644854, 1.959964)
        nominal = torch.erf(torch.tensor(levels) / math.sqrt(2.0))
        gaps = coverage_gap(nominal, levels)
        self.assertTrue(torch.allclose(gaps, torch.zeros_like(gaps), atol=1e-6))
        shifted = coverage_gap(nominal + 0.1, levels)
        self.assertTrue(torch.allclose(shifted, torch.full_like(shifted, 0.1)))

    def test_variance_calibration_slope_recovers_log_linear_relation(self) -> None:
        generator = torch.Generator().manual_seed(5)
        variance = torch.rand(256, generator=generator) + 0.1
        squared_error = 3.0 * variance
        self.assertAlmostEqual(
            variance_calibration_slope(variance, squared_error), 1.0, places=5
        )
        self.assertAlmostEqual(
            variance_calibration_slope(squared_error, variance), 1.0, places=5
        )

    def test_reliability_diagnostics_flags_single_bin_concentration(self) -> None:
        variance = torch.full((64,), 0.25)
        squared_error = torch.full((64,), 0.5)
        diagnostics = reliability_diagnostics(variance, squared_error, n_bins=10)
        self.assertAlmostEqual(diagnostics["modal_bin_fraction"], 1.0)
        self.assertEqual(diagnostics["populated_bin_count"], 1)
        self.assertAlmostEqual(diagnostics["max_overdispersion_ratio"], 0.5)


class ClusterBootstrapTests(unittest.TestCase):
    def test_cluster_bootstrap_resamples_whole_clusters_reproducibly(self) -> None:
        values = torch.tensor([0.0, 100.0, 1.0, 2.0, 3.0])
        labels = torch.tensor([10, 10, 20, 20, 20])
        samples: list[Tensor] = []
        estimates: list[float] = []

        def record_statistic(sample: Tensor) -> float:
            samples.append(sample.clone())
            estimate = float(sample.mean())
            estimates.append(estimate)
            return estimate

        rng_state = torch.random.get_rng_state()
        interval = cluster_bootstrap_ci(
            values,
            labels,
            record_statistic,
            n_resamples=128,
            confidence=0.8,
            seed=7,
        )
        self.assertTrue(torch.equal(rng_state, torch.random.get_rng_state()))

        allowed_samples = (
            torch.tensor([0.0, 100.0, 0.0, 100.0]),
            torch.tensor([0.0, 100.0, 1.0, 2.0, 3.0]),
            torch.tensor([1.0, 2.0, 3.0, 0.0, 100.0]),
            torch.tensor([1.0, 2.0, 3.0, 1.0, 2.0, 3.0]),
        )
        for sample in samples:
            self.assertTrue(
                any(torch.equal(sample, allowed) for allowed in allowed_samples)
            )
        for allowed in allowed_samples:
            self.assertTrue(any(torch.equal(sample, allowed) for sample in samples))

        expected = torch.quantile(
            torch.tensor(estimates, dtype=torch.float64),
            torch.tensor([0.1, 0.9], dtype=torch.float64),
        )
        self.assertTrue(torch.equal(interval, expected))
        repeated = cluster_bootstrap_ci(
            values,
            labels,
            lambda sample: sample.mean(),
            n_resamples=128,
            confidence=0.8,
            seed=7,
        )
        self.assertTrue(torch.equal(interval, repeated))

    def test_cluster_bootstrap_accepts_row_valued_samples(self) -> None:
        values = torch.tensor([[0.0, 10.0], [100.0, 20.0], [1.0, 30.0], [2.0, 40.0]])
        labels = torch.tensor([0, 0, 1, 1])
        interval = cluster_bootstrap_ci(
            values,
            labels,
            lambda sample: sample[:, 0].mean() / sample[:, 1].mean(),
            n_resamples=64,
            seed=4,
        )
        self.assertEqual(interval.shape, (2,))
        self.assertTrue(bool(torch.isfinite(interval).all()))
        self.assertLessEqual(float(interval[0]), float(interval[1]))

    def test_cluster_bootstrap_validates_inputs(self) -> None:
        values = torch.tensor([0.0, 1.0, 2.0, 3.0])
        labels = torch.tensor([0, 0, 1, 1])

        def statistic(sample: Tensor) -> Tensor:
            return sample.mean()

        invalid_options = (
            {"n_resamples": 0},
            {"n_resamples": True},
            {"confidence": 0.0},
            {"confidence": 1.0},
            {"confidence": math.nan},
            {"seed": -1},
            {"seed": True},
            {"seed": 2**63},
        )
        for options in invalid_options:
            with self.subTest(options=options), self.assertRaises(ValueError):
                cluster_bootstrap_ci(values, labels, statistic, **options)
        with self.assertRaisesRegex(ValueError, "one- or two-dimensional"):
            cluster_bootstrap_ci(values.reshape(1, 2, 2), labels, statistic)
        with self.assertRaisesRegex(ValueError, "matching leading dimensions"):
            cluster_bootstrap_ci(values.reshape(2, 2), labels, statistic)
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            cluster_bootstrap_ci(values[:0], labels[:0], statistic)
        with self.assertRaisesRegex(ValueError, "at least two clusters"):
            cluster_bootstrap_ci(values, torch.zeros(4, dtype=torch.long), statistic)
        with self.assertRaisesRegex(ValueError, "values.*finite"):
            cluster_bootstrap_ci(
                torch.tensor([0.0, math.inf, 2.0, 3.0]), labels, statistic
            )
        with self.assertRaisesRegex(ValueError, "cluster_labels.*finite"):
            cluster_bootstrap_ci(
                values, torch.tensor([0.0, 0.0, 1.0, math.nan]), statistic
            )
        with self.assertRaisesRegex(ValueError, "scalar"):
            cluster_bootstrap_ci(values, labels, lambda sample: sample, n_resamples=1)
        with self.assertRaisesRegex(ValueError, "finite"):
            cluster_bootstrap_ci(values, labels, lambda sample: math.nan, n_resamples=1)
        with self.assertRaisesRegex(ValueError, "real scalar"):
            cluster_bootstrap_ci(
                values,
                labels,
                lambda sample: torch.tensor(1.0 + 2.0j),
                n_resamples=1,
            )


if __name__ == "__main__":
    unittest.main()
