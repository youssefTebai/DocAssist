"""Abstention : seuil de confiance choisi sur la VALIDATION (jamais sur le test) et questions
qui départageraient le mieux les deux premières hypothèses."""

import numpy as np


def _verifier(conf, ok):
    if len(conf) != len(ok):
        raise ValueError("longueur différente entre confiances et résultats")


def courbe_couverture_precision(conf: np.ndarray, ok: np.ndarray) -> list[dict]:
    """Pour chaque seuil observé : part des cas répondus (couverture) et exactitude sur eux."""
    _verifier(conf, ok)
    points = []
    for s in sorted(set(conf.tolist()), reverse=True):
        masque = conf >= s
        points.append({"seuil": float(s), "couverture": float(masque.mean()),
                       "precision": float(ok[masque].mean())})  # fmt: skip
    return points


def choisir_seuil(conf: np.ndarray, ok: np.ndarray, precision_cible: float) -> dict:
    """Plus grande couverture dont l'exactitude atteint la cible ; sinon abstention totale."""
    meilleur = None
    for p in courbe_couverture_precision(conf, ok):
        if p["precision"] >= precision_cible and (
            meilleur is None or p["couverture"] > meilleur["couverture"]
        ):
            meilleur = p
    if meilleur is None:
        return {"seuil": float(np.max(conf)) + 1e-9, "couverture": 0.0, "precision": None,
                "atteignable": False, "precision_cible": precision_cible}  # fmt: skip
    return {**meilleur, "atteignable": True, "precision_cible": precision_cible}


def questions_discriminantes(
    coefs: np.ndarray, a: int, b: int, etats: np.ndarray, codes: list[str], k: int = 3
) -> list[tuple[str, float]]:
    """Evidences NON mentionnées dont le coefficient diffère le plus entre les classes a et b.

    `coefs` : (n_classes, n_evidences) ; `etats` : états d'extraction (0 = non mentionnée)."""
    ecart = np.abs(coefs[a, : len(codes)] - coefs[b, : len(codes)])
    candidats = [(codes[j], float(ecart[j])) for j in range(len(codes)) if etats[j] == 0]
    return sorted(candidats, key=lambda x: -x[1])[:k]
