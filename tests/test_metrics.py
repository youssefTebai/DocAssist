import numpy as np
import pytest

from minimedassist.differential.metrics import (
    brier_score,
    expected_calibration_error,
    topk_accuracy,
)

PROBS = np.array([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
Y = np.array([1, 1, 0])


def test_topk_accuracy_calculee_a_la_main():
    assert topk_accuracy(PROBS, Y, 1) == pytest.approx(1 / 3)
    assert topk_accuracy(PROBS, Y, 2) == pytest.approx(2 / 3)
    assert topk_accuracy(PROBS, Y, 3) == pytest.approx(1.0)


def test_brier_prediction_parfaite_et_uniforme():
    parfait = np.eye(4)
    assert brier_score(parfait, np.arange(4)) == pytest.approx(0.0)
    uniforme = np.full((5, 4), 0.25)
    assert brier_score(uniforme, np.zeros(5, dtype=int)) == pytest.approx(0.75)


def test_ece_parfaitement_calibre_et_sur_confiant():
    assert expected_calibration_error(np.eye(3), np.arange(3)) == pytest.approx(0.0)
    sur_confiant = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert expected_calibration_error(sur_confiant, np.array([0, 1])) == pytest.approx(0.5)


def test_ece_pondere_par_intervalle():
    # 2 patients à confiance 0.9 (1 juste sur 2) + 2 à confiance 0.6 (2 justes sur 2).
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.6, 0.4]])
    y = np.array([0, 1, 0, 0])
    # |0.5-0.9| * 2/4 + |1.0-0.6| * 2/4 = 0.2 + 0.2
    assert expected_calibration_error(probs, y, n_bins=15) == pytest.approx(0.4)
