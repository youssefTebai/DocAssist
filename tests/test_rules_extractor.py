import numpy as np

from minimedassist.nlp.rules import RulesExtractor

CODES = ["E_201", "E_91", "E_79", "E_97", "E_124"]


def _etats(texte):
    return RulesExtractor(CODES).predict([texte])[0].tolist()


def test_presence_simple():
    assert _etats("Il présente une toux et de la fièvre.") == [1, 1, 0, 0, 0]


def test_negation_pas_de():
    assert _etats("Elle n'a pas de fièvre. Elle présente une toux sèche.") == [1, 2, 0, 0, 0]


def test_negation_coordonnee_ni():
    assert _etats("Il ne présente ni toux ni fièvre.") == [2, 2, 0, 0, 0]


def test_negation_ne_porte_pas_sur_la_phrase_suivante():
    assert _etats("Sans toux. Fièvre à 39.") == [2, 1, 0, 0, 0]


def test_accents_et_majuscules_ignores():
    assert _etats("FIEVRE ET MAL DE GORGE") == [0, 1, 0, 1, 0]


def test_ne_fume_pas_est_niee():
    assert _etats("Il ne fume pas.") == [0, 0, 2, 0, 0]


def test_forme_de_sortie():
    r = RulesExtractor(CODES).predict(["toux", "rien"])
    assert r.shape == (2, 5) and r.dtype == np.int8
