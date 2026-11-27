import unittest

import torch

from worldmodels.calibration import auroc, pearson_correlation, select_stop_threshold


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


if __name__ == "__main__":
    unittest.main()
