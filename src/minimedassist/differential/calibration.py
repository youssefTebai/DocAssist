"""Calibration par température, évaluée par validation croisée à deux plis."""

import numpy as np
from scipy.optimize import minimize_scalar

from minimedassist.differential.metrics import brier_score, expected_calibration_error

TEMPERATURE_BOUNDS = (0.05, 20.0)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _log_perte(logits: np.ndarray, y: np.ndarray, t: float) -> float:
    p = softmax(logits / t)[np.arange(len(y)), y]
    return float(-np.mean(np.log(np.clip(p, 1e-12, 1.0))))


def fit_temperature(
    logits: np.ndarray, y: np.ndarray, bounds: tuple[float, float] = TEMPERATURE_BOUNDS
) -> float:
    """Température qui minimise la log-perte, bornée dans `bounds`."""
    y = np.asarray(y)
    res = minimize_scalar(lambda t: _log_perte(logits, y, t), bounds=bounds, method="bounded")
    return float(res.x)


def apply_temperature(logits: np.ndarray, t: float) -> np.ndarray:
    return softmax(logits / t)


def cross_fitted_report(logits: np.ndarray, y: np.ndarray, seed: int = 42) -> dict:
    """ECE/Brier avant et après calibration, sans évaluer sur les données d'ajustement.

    La température est ajustée sur un pli et évaluée sur l'autre (et inversement) ; les
    résultats sont moyennés. La température finale est ajustée sur toute la validation.
    """
    y = np.asarray(y)
    ordre = np.random.default_rng(seed).permutation(len(y))
    plis = np.array_split(ordre, 2)
    mesures = {"ece_before": [], "ece_after": [], "brier_before": [], "brier_after": []}
    for ajuste, evalue in ((plis[0], plis[1]), (plis[1], plis[0])):
        t = fit_temperature(logits[ajuste], y[ajuste])
        avant = softmax(logits[evalue])
        apres = apply_temperature(logits[evalue], t)
        mesures["ece_before"].append(expected_calibration_error(avant, y[evalue]))
        mesures["ece_after"].append(expected_calibration_error(apres, y[evalue]))
        mesures["brier_before"].append(brier_score(avant, y[evalue]))
        mesures["brier_after"].append(brier_score(apres, y[evalue]))
    rapport = {cle: float(np.mean(valeurs)) for cle, valeurs in mesures.items()}
    rapport["temperature"] = fit_temperature(logits, y)
    return rapport
