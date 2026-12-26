import numpy as np

from minimedassist.differential.calibration import (
    apply_temperature,
    cross_fitted_report,
    fit_temperature,
    softmax,
)


def _surconfiant(n=4000, k=5, facteur=5.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, size=(n, k))
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(k, p=row) for row in p])
    return z * facteur, y


def test_softmax_somme_a_un_et_stable():
    p = softmax(np.array([[1000.0, 0.0, -1000.0], [0.0, 0.0, 0.0]]))
    assert not np.isnan(p).any()
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(p[0], [1.0, 0.0, 0.0], atol=1e-12)


def test_temperature_retrouve_le_facteur_de_sur_confiance():
    logits, y = _surconfiant(facteur=5.0)
    assert 3.5 < fit_temperature(logits, y) < 6.5


def test_temperature_logits_parfaitement_separes_reste_dans_les_bornes():
    y = np.arange(5)
    logits = np.eye(5) * 50.0
    t = fit_temperature(logits, y)
    assert np.isfinite(t)
    assert 0.05 <= t <= 20.0


def test_temperature_deja_calibre_proche_de_un():
    logits, y = _surconfiant(facteur=1.0)
    assert 0.8 < fit_temperature(logits, y) < 1.25


def test_apply_temperature_donne_des_probabilites():
    p = apply_temperature(np.array([[2.0, 0.0]]), 2.0)
    np.testing.assert_allclose(p, softmax(np.array([[1.0, 0.0]])))


def test_rapport_validation_croisee():
    logits, y = _surconfiant(facteur=5.0)
    r = cross_fitted_report(logits, y, seed=42)
    assert set(r) == {"ece_before", "ece_after", "brier_before", "brier_after", "temperature"}
    assert r["ece_after"] <= r["ece_before"]
    assert r["brier_after"] <= r["brier_before"]
    assert 3.5 < r["temperature"] < 6.5
    assert r == cross_fitted_report(logits, y, seed=42)
