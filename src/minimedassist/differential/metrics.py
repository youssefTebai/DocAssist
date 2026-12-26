"""Métriques du différentiel : top-k, erreur de calibration attendue (ECE), score de Brier."""

import numpy as np


def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    """Part des patients dont la vraie classe est parmi les k plus probables."""
    top = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    return float((top == np.asarray(y)[:, None]).any(axis=1).mean())


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """ECE sur la confiance de la classe prédite, `n_bins` intervalles de largeur égale."""
    y = np.asarray(y)
    conf = probs.max(axis=1)
    juste = (probs.argmax(axis=1) == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        masque = bins == b
        if masque.any():
            ece += masque.mean() * abs(juste[masque].mean() - conf[masque].mean())
    return float(ece)


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    """Moyenne sur les patients de la somme sur les classes de (p_k - 1[y=k])²."""
    cible = np.zeros_like(probs, dtype=float)
    cible[np.arange(len(probs)), np.asarray(y)] = 1.0
    return float(((probs - cible) ** 2).sum(axis=1).mean())
