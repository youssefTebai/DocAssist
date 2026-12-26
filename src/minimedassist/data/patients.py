"""Lecture des patients DDXPlus et analyse du champ EVIDENCES."""

import ast
import zipfile
from pathlib import Path

import pandas as pd

from minimedassist.data.catalog import Evidence

_SEP_VALEUR = "_@_"


def parse_evidences(raw: object, catalog: dict[str, Evidence]) -> tuple[list[str], int]:
    """Renvoie (codes binaires présents triés sans doublon, nombre d'entrées non binaires écartées).

    Lève ValueError (message sans contenu de la ligne) si le champ est mal formé, si un code est
    absent du catalogue, ou si une evidence binaire porte une valeur.
    """
    try:
        items = ast.literal_eval(raw)  # type: ignore[arg-type]
    except (ValueError, SyntaxError, TypeError):
        raise ValueError("Champ EVIDENCES mal formé (liste de chaînes attendue).") from None
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
        raise ValueError("Champ EVIDENCES mal formé (liste de chaînes attendue).")
    binaires: set[str] = set()
    non_binaires = 0
    for item in items:
        base = item.split(_SEP_VALEUR, 1)[0]
        evidence = catalog.get(base)
        if evidence is None:
            raise ValueError(f"Code d'evidence inconnu du catalogue : {base}")
        if not evidence.binary:
            non_binaires += 1
        elif _SEP_VALEUR in item:
            raise ValueError(f"L'evidence binaire {base} ne devrait pas porter de valeur.")
        else:
            binaires.add(base)
    return sorted(binaires), non_binaires


def read_patients_zip(path: Path, catalog: dict[str, Evidence]) -> pd.DataFrame:
    """Lit le zip de patients ; colonnes row_id, age, sex, pathology, evidences, n_nonbinary."""
    with zipfile.ZipFile(path) as z:
        membres = z.namelist()
        if len(membres) != 1:
            raise ValueError("Le zip de patients doit contenir exactement un fichier CSV.")
        with z.open(membres[0]) as f:
            brut = pd.read_csv(f, usecols=["AGE", "SEX", "PATHOLOGY", "EVIDENCES"])
    evidences: list[list[str]] = []
    n_nonbinary: list[int] = []
    for row_id, raw in enumerate(brut["EVIDENCES"]):
        try:
            codes, n = parse_evidences(raw, catalog)
        except ValueError as e:
            raise ValueError(f"Patient ligne {row_id} : {e}") from None
        evidences.append(codes)
        n_nonbinary.append(n)
    return pd.DataFrame(
        {
            "row_id": range(len(brut)),
            "age": brut["AGE"].astype(int),
            "sex": brut["SEX"].astype(str),
            "pathology": brut["PATHOLOGY"].astype(str),
            "evidences": evidences,
            "n_nonbinary": n_nonbinary,
        }
    )
