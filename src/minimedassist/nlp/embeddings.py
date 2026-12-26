"""Word2Vec entraîné sur nos propres récits (jamais sur val/test) + moyenne des vecteurs."""

import re
import zlib

import numpy as np
from gensim.models import Word2Vec

from minimedassist.nlp.learned import PerEvidenceLR

_MOT = re.compile(r"[^\W\d_]+'?|\d+")


def tokeniser(texte: str) -> list[str]:
    """Minuscules, accents conservés, apostrophe collée au mot qui précède (« n' », « d' »)."""
    return _MOT.findall(texte.lower().replace("’", "'"))


def _hash_stable(cle: str) -> int:
    return zlib.crc32(cle.encode("utf-8"))


def entrainer_word2vec(
    phrases: list[list[str]], *, dim: int = 100, seed: int = 42, epochs: int = 20
) -> Word2Vec:
    """Skip-gram, fenêtre 5, 1 thread + hachage stable : résultat reproductible."""
    return Word2Vec(
        sentences=phrases, vector_size=dim, window=5, min_count=2, sg=1, epochs=epochs,
        seed=seed, workers=1, hashfxn=_hash_stable,
    )  # fmt: skip


def moyenne_vecteurs(w2v: Word2Vec, tokens: list[str]) -> np.ndarray:
    vecteurs = [w2v.wv[t] for t in tokens if t in w2v.wv]
    if not vecteurs:
        return np.zeros(w2v.vector_size, dtype=np.float32)
    return np.mean(vecteurs, axis=0)


class Word2VecExtractor:
    """Moyenne des vecteurs Word2Vec + régression logistique par evidence (perd l'ordre)."""

    def __init__(self, codes: list[str], dim: int = 100, C: float = 10.0, seed: int = 42):
        self.codes, self.dim, self.C, self.seed = list(codes), dim, C, seed

    def _features(self, textes: list[str]) -> np.ndarray:
        brut = np.stack([moyenne_vecteurs(self.w2v_, tokeniser(t)) for t in textes])
        return (brut - self.moy_) / self.ecart_

    def fit(self, textes: list[str], etats: np.ndarray):
        self.w2v_ = entrainer_word2vec([tokeniser(t) for t in textes], dim=self.dim, seed=self.seed)
        brut = np.stack([moyenne_vecteurs(self.w2v_, tokeniser(t)) for t in textes])
        self.moy_, self.ecart_ = brut.mean(axis=0), brut.std(axis=0) + 1e-8
        self.classifieur_ = PerEvidenceLR(self.C, self.seed).fit(self._features(textes), etats)
        return self

    def predict_proba(self, textes: list[str]) -> np.ndarray:
        return self.classifieur_.predict_proba(self._features(textes))

    def predict(self, textes: list[str]) -> np.ndarray:
        return self.predict_proba(textes).argmax(axis=2).astype(np.int8)
