"""Jeux de récits étiquetés par split. Le split « test » n'est généré qu'avec l'autorisation
explicite d'évaluation finale (même verrou que `load_split`)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from minimedassist.data.split import DEFAULT_DATA_DIR, SEED, load_split
from minimedassist.nlp.narratives import generate_narrative


@dataclass(frozen=True)
class NarrativeSet:
    textes: list[str]
    etats: np.ndarray  # (n, nb_evidences) int8 : 0 non mentionnée, 1 présente, 2 niée
    codes: list[str]
    row_ids: list[int]
    pathologies: list[str]
    ages: list[int]
    sexes: list[str]


def prevalence_train(train: pd.DataFrame, codes: list[str]) -> dict[str, float]:
    return {c: float(train["evidences"].map(lambda liste, c=c: c in liste).mean()) for c in codes}


def build_from_frame(
    df: pd.DataFrame,
    codes: list[str],
    prevalence: dict[str, float],
    *,
    mode: str,
    seed: int = SEED,
) -> NarrativeSet:
    textes, lignes = [], []
    for ligne in df.itertuples(index=False):
        presentes = {c for c in ligne.evidences if c in set(codes)}
        texte, etats = generate_narrative(
            row_id=int(ligne.row_id), age=int(ligne.age), sex=str(ligne.sex),
            present=presentes, codes=codes, prevalence=prevalence, mode=mode, seed=seed,
        )  # fmt: skip
        textes.append(texte)
        lignes.append([etats[c] for c in codes])
    return NarrativeSet(
        textes=textes,
        etats=np.array(lignes, dtype=np.int8),
        codes=list(codes),
        row_ids=[int(x) for x in df["row_id"]],
        pathologies=[str(x) for x in df["pathology"]],
        ages=[int(x) for x in df["age"]],
        sexes=[str(x) for x in df["sex"]],
    )


def build_split(
    split: str,
    codes: list[str],
    *,
    final_evaluation: bool = False,
    data_dir: Path = DEFAULT_DATA_DIR,
    seed: int = SEED,
    mode: str | None = None,
) -> NarrativeSet:
    """train -> variantes non réservées ; val/test -> toutes les variantes (sauf `mode` imposé)."""
    df = load_split(split, final_evaluation=final_evaluation, data_dir=data_dir)
    prev = prevalence_train(load_split("train", data_dir=data_dir), codes)
    mode = mode or ("train" if split == "train" else "eval")
    return build_from_frame(df, codes, prev, mode=mode, seed=seed)
