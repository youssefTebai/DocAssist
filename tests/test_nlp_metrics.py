import numpy as np
import pytest

from minimedassist.nlp.metrics import (
    extraction_report,
    f1_from_counts,
    paired_bootstrap,
    per_doc_counts,
)

Y = np.array([[1, 2, 0], [0, 1, 2]], dtype=np.int8)


def test_parfait():
    types = {"A": "symptome", "B": "symptome", "C": "antecedent"}
    r = extraction_report(Y, Y, ["A", "B", "C"], types)
    assert r["f1_mentions"] == 1.0
    assert r["f1_presente"] == 1.0 and r["f1_niee"] == 1.0
    assert r["exact_match_doc"] == 1.0
    assert r["par_type"]["antecedent"]["f1_mentions"] == 1.0


def test_comptes_polarite_inversee_compte_fp_et_fn():
    pred = np.array([[2, 2, 0], [0, 1, 2]], dtype=np.int8)  # A : présente prédite niée
    tp, fp, fn = per_doc_counts(Y, pred)
    assert (tp.tolist(), fp.tolist(), fn.tolist()) == ([1, 2], [1, 0], [1, 0])
    r = extraction_report(Y, pred, ["A", "B", "C"], {})
    assert r["f1_detection"] == 1.0  # la mention est détectée, seule la polarité est fausse
    assert r["f1_mentions"] < 1.0
    assert r["f1_presente"] < r["f1_niee"] + 1e-9 or r["f1_niee"] < 1.0


def test_f1_sans_mention_est_zero_pas_nan():
    assert f1_from_counts(0, 0, 0) == 0.0


def test_formes_incoherentes_refusees():
    with pytest.raises(ValueError, match="forme"):
        extraction_report(Y, Y[:1], ["A", "B", "C"], {})


def test_bootstrap_apparie_modele_meilleur():
    rng = np.random.default_rng(0)
    vrai = rng.integers(0, 3, size=(200, 5)).astype(np.int8)
    bon = vrai.copy()
    mauvais = vrai.copy()
    mauvais[:, 0] = 0
    r = paired_bootstrap(vrai, bon, mauvais, n_boot=300, seed=1)
    assert r["diff"] > 0 and r["ic95"][0] > 0 and r["p"] < 0.05
    r2 = paired_bootstrap(vrai, bon, bon, n_boot=100, seed=1)
    assert r2["diff"] == 0.0 and r2["p"] == 1.0
