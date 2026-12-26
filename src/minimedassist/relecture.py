"""Relecture médicale : accord médecin / assistant, lecture stricte des feuilles remplies."""

import csv
from collections import Counter
from pathlib import Path


def _verifier(a: list, b: list) -> None:
    if not a or len(a) != len(b):
        raise ValueError("Les deux listes doivent avoir la même longueur (non nulle)")


def accord_brut(a: list[str], b: list[str]) -> float:
    _verifier(a, b)
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def kappa_cohen(a: list[str], b: list[str]) -> float:
    """Kappa de Cohen ; 1,0 si les deux relecteurs n'utilisent qu'une même classe."""
    _verifier(a, b)
    n = len(a)
    po = accord_brut(a, b)
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    return 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)


def divergences(ids: list[str], a: list[str], b: list[str]) -> list[tuple[str, str, str]]:
    _verifier(a, b)
    return [(i, x, y) for i, x, y in zip(ids, a, b, strict=True) if x != y]


def lire_feuille(
    chemin: Path, colonne_id: str, colonne_reponse: str, valides: set[str]
) -> dict[str, str]:
    """Lit une feuille CSV (séparateur « ; »). Toute réponse absente ou hors liste est une erreur
    explicite qui nomme les identifiants fautifs (jamais le contenu du texte)."""
    reponses: dict[str, str] = {}
    fautifs: list[str] = []
    with open(chemin, encoding="utf-8-sig", newline="") as f:
        for ligne in csv.DictReader(f, delimiter=";"):
            r = (ligne.get(colonne_reponse) or "").strip().lower()
            if r not in valides:
                fautifs.append(ligne[colonne_id])
            reponses[ligne[colonne_id]] = r
    if fautifs:
        raise ValueError(
            f"Réponses absentes ou invalides pour {len(fautifs)} ligne(s) : "
            f"{', '.join(fautifs[:20])}{' …' if len(fautifs) > 20 else ''}. "
            f"Valeurs permises : {', '.join(sorted(valides))}"
        )
    return reponses
