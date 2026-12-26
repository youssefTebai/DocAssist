"""Recherche lexicale BM25 (Okapi) sur les passages, et vérification de citation."""

import math
import re
import unicodedata
from collections import Counter

from minimedassist.sources.corpus import Passage

_MOTS_VIDES = set(
    "le la les un une des de du d l et ou en au aux a est sont dans par pour sur que qui ce se "
    "ne pas "
    "il elle son sa ses avec plus mais comme cette ces y s n c qu".split()
)


def normaliser(texte: str) -> str:
    nfd = unicodedata.normalize("NFD", texte.lower().replace("’", "'"))
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def tokens(texte: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", normaliser(texte)) if t not in _MOTS_VIDES]


class BM25:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages, self.k1, self.b = passages, k1, b
        self._tf = [Counter(tokens(f"{p.titre} {p.section} {p.texte}")) for p in passages]
        self._len = [sum(c.values()) for c in self._tf]
        self._moy = sum(self._len) / max(len(self._len), 1)
        n = len(passages)
        df = Counter(t for c in self._tf for t in c)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def rechercher(
        self, requete: str, k: int = 3, prefixe: str | None = None
    ) -> list[tuple[Passage, float]]:
        mots = [m for m in tokens(requete) if m in self._idf]
        if not mots:
            return []
        notes = []
        for i, tf in enumerate(self._tf):
            if prefixe is not None and not self.passages[i].id.startswith(prefixe):
                notes.append(0.0)
                continue
            s = 0.0
            for m in mots:
                f = tf.get(m, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self._len[i] / self._moy)
                    s += self._idf[m] * f * (self.k1 + 1) / norm
            notes.append(s)
        ordre = sorted(range(len(notes)), key=lambda i: -notes[i])[:k]
        return [(self.passages[i], notes[i]) for i in ordre if notes[i] > 0]


def verifier_citation(passage: Passage, extrait: str) -> bool:
    """Vrai si l'extrait cité figure mot pour mot (casse et accents ignorés) dans le passage."""
    e = " ".join(normaliser(extrait).split())
    return bool(e) and e in " ".join(normaliser(passage.texte).split())
