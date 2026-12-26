"""Modèles de base du différentiel : a priori des classes et régression logistique."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from minimedassist.differential.calibration import softmax

C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)


class PriorBaseline:
    """Prédit toujours la fréquence des classes du jeu d'entraînement."""

    def fit(self, y: np.ndarray, n_classes: int | None = None) -> "PriorBaseline":
        y = np.asarray(y)
        k = n_classes if n_classes is not None else int(y.max()) + 1
        self.frequences_ = np.bincount(y, minlength=k) / len(y)
        return self

    def predict_proba(self, n: int) -> np.ndarray:
        return np.tile(self.frequences_, (n, 1))


def train_logreg(x: np.ndarray, y: np.ndarray, C: float, seed: int = 42) -> LogisticRegression:
    """Régression logistique multinomiale ; refuse un train auquel il manque une classe."""
    model = LogisticRegression(alpha=1.0 / C, max_iter=2000, random_state=seed)
    model.fit(x, y)
    if not np.array_equal(model.classes_, np.arange(len(model.classes_))):
        raise ValueError(
            "Les classes du jeu d'entraînement ne sont pas 0..K-1 : une classe est absente."
        )
    return model


def logits_of(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    """Scores bruts (n × K, K >= 3) dont la colonne j correspond à la classe j."""
    return model.decision_function(x)


def tune_C(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    grid: tuple[float, ...] = C_GRID,
) -> float:
    """C de plus faible log-perte sur la validation (égalité : le plus petit C)."""
    y_val = np.asarray(y_val)
    meilleur, meilleure_perte = None, np.inf
    for c in sorted(grid):
        probs = softmax(logits_of(train_logreg(x_tr, y_tr, c), x_val))
        perte = float(-np.mean(np.log(np.clip(probs[np.arange(len(y_val)), y_val], 1e-12, 1.0))))
        if perte < meilleure_perte:
            meilleur, meilleure_perte = c, perte
    return meilleur
