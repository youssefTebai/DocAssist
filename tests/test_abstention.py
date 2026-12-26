import numpy as np
import pytest

from minimedassist.abstention import (
    choisir_seuil,
    courbe_couverture_precision,
    questions_discriminantes,
)


def test_seuil_atteint_la_precision_cible_avec_la_plus_grande_couverture():
    conf = np.array([0.99, 0.95, 0.9, 0.8, 0.7, 0.6])
    ok = np.array([1, 1, 1, 0, 1, 0], dtype=bool)
    r = choisir_seuil(conf, ok, precision_cible=1.0)
    assert r["seuil"] == pytest.approx(0.9)
    assert r["couverture"] == pytest.approx(3 / 6) and r["precision"] == 1.0
    r2 = choisir_seuil(conf, ok, precision_cible=0.8)
    assert r2["couverture"] == pytest.approx(5 / 6) and r2["precision"] == pytest.approx(0.8)


def test_cible_inatteignable_force_l_abstention_totale():
    conf = np.array([0.9, 0.8])
    ok = np.array([0, 0], dtype=bool)
    r = choisir_seuil(conf, ok, precision_cible=0.95)
    assert r["atteignable"] is False and r["couverture"] == 0.0 and r["seuil"] > 0.9


def test_courbe_couverture_croissante_quand_le_seuil_baisse():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.3, 1, 200)
    ok = rng.uniform(size=200) < conf
    courbe = courbe_couverture_precision(conf, ok)
    couvertures = [p["couverture"] for p in courbe]
    assert couvertures == sorted(couvertures)  # seuil décroissant => couverture croissante


def test_entrees_incoherentes_refusees():
    with pytest.raises(ValueError, match="longueur"):
        choisir_seuil(np.array([0.5]), np.array([True, False]), 0.9)


def test_questions_discriminantes_classe_par_ecart_des_coefficients():
    coef = np.array([[2.0, 0.0, 1.0], [-2.0, 0.0, 0.0]])
    etats = np.array([0, 1, 0])  # evidence 1 déjà mentionnée -> exclue
    codes = ["E_a", "E_b", "E_c"]
    r = questions_discriminantes(coef, 0, 1, etats, codes, k=2)
    assert [c for c, _ in r] == ["E_a", "E_c"]
