import numpy as np

from minimedassist.nlp.hybrid import HybridExtractor, combiner


class Faux:
    def __init__(self, sortie):
        self.sortie = np.array(sortie, dtype=np.int8)

    def predict(self, textes):
        return self.sortie


def test_combiner_regles_prioritaires_modele_complete():
    regles = np.array([[1, 0, 2, 0]], dtype=np.int8)
    modele = np.array([[2, 2, 0, 0]], dtype=np.int8)
    assert combiner(regles, modele).tolist() == [[1, 2, 2, 0]]


def test_extracteur_hybride_appelle_les_deux():
    h = HybridExtractor(Faux([[0, 1]]), Faux([[2, 0]]))
    assert h.predict(["x"]).tolist() == [[2, 1]]
