import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from robustness import calibration_error, error_when_keeping  # noqa: E402


def test_error_when_keeping_splits_ties_evenly_and_ignores_row_order():
    y = np.array([0, 1, 0, 1, 1, 1.0])
    assert error_when_keeping(np.arange(6.0), y, 0.5) == 1 / 3
    assert np.isclose(error_when_keeping(np.zeros(6), y, 0.5), y.mean())
    risk = np.array([0, 1, 1, 1, 1, 2.0])
    o = np.random.default_rng(0).permutation(6)
    assert np.isclose(error_when_keeping(risk, y, 0.5), error_when_keeping(risk[o], y[o], 0.5))
    assert np.isclose(error_when_keeping(risk, y, 0.5), (0 + 2 * 0.75) / 3)


def test_calibration_error_is_zero_only_for_matching_rates():
    y = np.tile([0, 0, 0, 1.0], 100)
    assert calibration_error(np.full(400, 0.25), y) < 1e-9
    assert np.isclose(calibration_error(np.full(400, 0.75), y), 0.5)
