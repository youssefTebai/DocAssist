import numpy as np

from minimedassist.nlp.learned import PerEvidenceLR, TfidfExtractor

TEXTES = (
    ["il présente une toux sèche", "toux persistante depuis hier", "fièvre et toux"] * 8
    + ["pas de toux", "il n'a pas de toux", "sans toux ni fièvre"] * 8
    + ["rien à signaler", "patient calme", "consultation de routine"] * 8
)
ETATS = np.array([[1]] * 24 + [[2]] * 24 + [[0]] * 24, dtype=np.int8)


def test_tfidf_apprend_la_negation():
    modele = TfidfExtractor(["E_201"], C=10.0).fit(TEXTES, ETATS)
    pred = modele.predict(["une toux sèche", "pas de toux", "rien de particulier"])
    assert pred.ravel().tolist() == [1, 2, 0]
    assert pred.dtype == np.int8


def test_probabilites_sommes_a_un():
    modele = TfidfExtractor(["E_201"], C=10.0).fit(TEXTES, ETATS)
    proba = modele.predict_proba(["toux", "pas de toux"])
    assert proba.shape == (2, 1, 3)
    assert np.allclose(proba.sum(axis=2), 1.0)


def test_etat_jamais_vu_a_l_entrainement_ne_plante_pas():
    etats = np.where(ETATS == 2, 0, ETATS).astype(np.int8)  # aucune négation vue
    modele = TfidfExtractor(["E_201"], C=1.0).fit(TEXTES, etats)
    proba = modele.predict_proba(["pas de toux"])
    assert proba.shape == (1, 1, 3) and proba[0, 0, 2] == 0.0


def test_per_evidence_lr_sur_matrice_dense():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 4))
    y = np.stack([(x[:, 0] > 0).astype(np.int8), (x[:, 1] > 0).astype(np.int8) * 2], axis=1)
    m = PerEvidenceLR(C=10.0).fit(x, y)
    assert (m.predict(x) == y).mean() > 0.9
