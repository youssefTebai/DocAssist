"""Hybride : les règles (rappel sur le vocabulaire courant) sont prioritaires ; le modèle appris
complète les evidences que les règles n'ont pas détectées."""

import numpy as np


def combiner(regles: np.ndarray, modele: np.ndarray) -> np.ndarray:
    return np.where(regles != 0, regles, modele).astype(np.int8)


class HybridExtractor:
    def __init__(self, regles, modele):
        self.regles, self.modele = regles, modele

    def predict(self, textes: list[str]) -> np.ndarray:
        return combiner(self.regles.predict(textes), self.modele.predict(textes))
