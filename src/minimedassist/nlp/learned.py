"""Extracteurs appris : une régression logistique à 3 états par evidence sur des
représentations de texte (TF-IDF ici ; Word2Vec dans `embeddings.py`)."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

NB_ETATS = 3


class PerEvidenceLR:
    """Une LogisticRegression multinomiale par evidence ; états absents du train => proba 0."""

    def __init__(self, C: float = 10.0, seed: int = 42):
        self.C, self.seed = C, seed

    def fit(self, x, etats: np.ndarray):
        self.modeles_ = []
        for j in range(etats.shape[1]):
            y = etats[:, j]
            if len(np.unique(y)) == 1:
                self.modeles_.append(int(y[0]))
                continue
            m = LogisticRegression(alpha=1.0 / self.C, max_iter=300, random_state=self.seed)
            self.modeles_.append(m.fit(x, y))
        return self

    def predict_proba(self, x) -> np.ndarray:
        n = x.shape[0]
        sortie = np.zeros((n, len(self.modeles_), NB_ETATS))
        for j, m in enumerate(self.modeles_):
            if isinstance(m, int):
                sortie[:, j, m] = 1.0
                continue
            sortie[:, j, m.classes_.astype(int)] = m.predict_proba(x)
        return sortie

    def predict(self, x) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=2).astype(np.int8)


class TfidfExtractor:
    """TF-IDF (mots 1 à 3-grammes, accents normalisés) + régression logistique par evidence."""

    def __init__(self, codes: list[str], C: float = 10.0, seed: int = 42):
        self.codes, self.C, self.seed = list(codes), C, seed

    def fit(self, textes: list[str], etats: np.ndarray):
        self.vectoriseur_ = TfidfVectorizer(
            ngram_range=(1, 3), min_df=2, sublinear_tf=True, strip_accents="unicode"
        )
        x = self.vectoriseur_.fit_transform(textes)
        self.classifieur_ = PerEvidenceLR(self.C, self.seed).fit(x, etats)
        return self

    def predict_proba(self, textes: list[str]) -> np.ndarray:
        return self.classifieur_.predict_proba(self.vectoriseur_.transform(textes))

    def predict(self, textes: list[str]) -> np.ndarray:
        return self.predict_proba(textes).argmax(axis=2).astype(np.int8)
