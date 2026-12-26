import numpy as np
import pytest

from minimedassist.differential.calibration import softmax
from minimedassist.differential.metrics import topk_accuracy
from minimedassist.differential.model import (
    PriorBaseline,
    logits_of,
    train_logreg,
    tune_C,
)


def _jeu(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, size=n)
    x = rng.normal(0, 0.3, size=(n, 4))
    x[np.arange(n), y] += 3.0  # classe j <-> colonne j : séparable
    return x.astype(np.float32), y


def test_prior_baseline_frequences_du_train():
    prior = PriorBaseline().fit(np.array([0, 0, 1, 2]), n_classes=3)
    p = prior.predict_proba(2)
    assert p.shape == (2, 3)
    np.testing.assert_allclose(p[0], [0.5, 0.25, 0.25])
    np.testing.assert_allclose(p.sum(axis=1), 1.0)


def test_train_logreg_separable_top1_parfait():
    x, y = _jeu()
    model = train_logreg(x, y, C=1.0)
    assert topk_accuracy(softmax(logits_of(model, x)), y, 1) == 1.0


def test_logits_forme():
    x, y = _jeu()
    assert logits_of(train_logreg(x, y, C=1.0), x).shape == (len(y), 3)


def test_classe_absente_du_train_refusee():
    x = np.zeros((4, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="classes"):
        train_logreg(x, np.array([0, 2, 2, 0]), C=1.0)


def test_tune_C_choisit_dans_la_grille_sur_la_validation():
    x_tr, y_tr = _jeu(seed=0)
    x_val, y_val = _jeu(seed=1)
    grille = (0.01, 1.0, 100.0)
    c = tune_C(x_tr, y_tr, x_val, y_val, grid=grille)
    assert c in grille
    assert c > 0.01  # données séparables : une régularisation forte nuit


def test_entrainement_reproductible():
    x, y = _jeu()
    a = logits_of(train_logreg(x, y, C=1.0, seed=42), x)
    b = logits_of(train_logreg(x, y, C=1.0, seed=42), x)
    np.testing.assert_array_equal(a, b)
