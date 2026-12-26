import numpy as np
import pytest

pytest.importorskip("gensim")

from minimedassist.nlp.embeddings import (  # noqa: E402
    Word2VecExtractor,
    entrainer_word2vec,
    moyenne_vecteurs,
    tokeniser,
)

TEXTES = (
    ["il présente une toux sèche et de la fièvre", "toux persistante et fièvre élevée"] * 30
    + ["pas de toux ni de fièvre", "il n'a pas de fièvre"] * 30
    + ["rien à signaler consultation de routine", "patient calme sans plainte"] * 30
)
ETATS = np.array([[1]] * 60 + [[2]] * 60 + [[0]] * 60, dtype=np.int8)


def test_tokeniseur_apostrophes_et_accents_conserves():
    attendu = ["il", "n'", "a", "pas", "d'", "œdème", "38", "c"]
    assert tokeniser("Il n'a pas d'œdème, 38 °C.") == attendu


def test_word2vec_deterministe():
    a = entrainer_word2vec([tokeniser(t) for t in TEXTES], dim=16, seed=7)
    b = entrainer_word2vec([tokeniser(t) for t in TEXTES], dim=16, seed=7)
    assert np.allclose(a.wv["toux"], b.wv["toux"])


def test_moyenne_mot_inconnu_donne_vecteur_nul():
    w2v = entrainer_word2vec([tokeniser(t) for t in TEXTES], dim=16, seed=7)
    assert np.allclose(moyenne_vecteurs(w2v, ["zzz_inconnu"]), 0.0)
    assert moyenne_vecteurs(w2v, ["toux", "fièvre"]).shape == (16,)


def test_extracteur_word2vec_detecte_la_presence():
    m = Word2VecExtractor(["E_201"], dim=16, C=10.0).fit(TEXTES, ETATS)
    pred = m.predict(["toux sèche et fièvre", "rien à signaler"]).ravel().tolist()
    assert pred[0] == 1 and pred[1] == 0
