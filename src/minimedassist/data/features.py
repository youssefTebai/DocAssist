"""Evidences retenues (binaires, support suffisant sur le train) et matrice de caractéristiques."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from minimedassist.data.catalog import Evidence, load_evidences
from minimedassist.data.split import DEFAULT_DATA_DIR, load_split

MIN_SUPPORT = 200
TOP_N_EVIDENCES = 40
_SEXES = {"F": 0.0, "M": 1.0}


def select_evidences(
    train: pd.DataFrame,
    catalog: dict[str, Evidence],
    min_support: int = MIN_SUPPORT,
    top_n: int | None = None,
) -> list[str]:
    """Codes binaires présents chez au moins `min_support` patients du train, triés.

    Si `top_n` est donné, on ne garde que les `top_n` plus fréquents (égalité : par code).
    """
    support = Counter(code for codes in train["evidences"] for code in set(codes))
    for code in support:
        if code not in catalog:
            raise ValueError(f"Code d'evidence inconnu du catalogue : {code}")
    retenus = [(c, n) for c, n in support.items() if catalog[c].binary and n >= min_support]
    if top_n is not None:
        retenus = sorted(retenus, key=lambda cn: (-cn[1], cn[0]))[:top_n]
    return sorted(c for c, _ in retenus)


def build_features(df: pd.DataFrame, evidence_codes: list[str]) -> np.ndarray:
    """Matrice float32 n × (len(codes)+2) : indicateurs « présente », âge/100, sexe (M=1)."""
    index = {code: j for j, code in enumerate(evidence_codes)}
    x = np.zeros((len(df), len(evidence_codes) + 2), dtype=np.float32)
    for i, codes in enumerate(df["evidences"]):
        for code in codes:
            j = index.get(code)
            if j is not None:
                x[i, j] = 1.0
    x[:, -2] = df["age"].to_numpy(dtype=np.float32) / 100.0
    sexes = df["sex"].tolist()
    inconnus = sorted(set(sexes) - set(_SEXES))
    if inconnus:
        raise ValueError(f"Valeur de sexe inattendue : {', '.join(map(str, inconnus))}")
    x[:, -1] = [_SEXES[s] for s in sexes]
    return x


def freeze_evidences(codes: list[str], catalog: dict[str, Evidence], path: Path) -> None:
    """Écrit la liste gelée des evidences ; refuse tout code inconnu ou non binaire."""
    lignes = []
    for code in codes:
        evidence = catalog.get(code)
        if evidence is None or not evidence.binary:
            raise ValueError(f"Evidence {code} : inconnue du catalogue ou non binaire.")
        lignes.append(
            {
                "code": code,
                "libelle_fr": evidence.libelle_fr,
                "libelle_en": evidence.libelle_en,
                "is_antecedent": evidence.is_antecedent,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lignes, indent=2, ensure_ascii=False), encoding="utf-8")


def load_frozen_evidences(path: Path) -> list[str]:
    return [ligne["code"] for ligne in json.loads(path.read_text(encoding="utf-8"))]


def propose_evidences(
    data_dir: Path,
    catalog_path: Path,
    min_support: int = MIN_SUPPORT,
    top_n: int | None = None,
) -> list[str]:
    """Propose les evidences à retenir d'après le split `train` seul (le test n'est pas lu)."""
    train = load_split("train", data_dir=data_dir)
    return select_evidences(train, load_evidences(catalog_path), min_support, top_n)


def main() -> None:
    """Affiche la proposition ; avec --freeze, écrit data/processed/evidences_frozen.json."""
    import argparse

    from minimedassist.data.ingest import DEFAULT_RAW_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", help="écrire la liste gelée")
    args = parser.parse_args()
    catalogue_path = DEFAULT_RAW_DIR / "release_evidences.json"
    catalogue = load_evidences(catalogue_path)
    codes = propose_evidences(DEFAULT_DATA_DIR, catalogue_path, top_n=TOP_N_EVIDENCES)
    train = load_split("train", data_dir=DEFAULT_DATA_DIR)
    support = Counter(c for liste in train["evidences"] for c in set(liste))
    print(f"{len(codes)} evidences retenues (top {TOP_N_EVIDENCES}, {len(train)} patients)")
    for code in codes:
        e = catalogue[code]
        genre = "antécédent" if e.is_antecedent else "symptôme"
        print(f"{code:8s} {genre:11s} {support[code]:6d}  {e.libelle_fr}")
    if args.freeze:
        cible = DEFAULT_DATA_DIR / "evidences_frozen.json"
        freeze_evidences(codes, catalogue, cible)
        print(f"Liste gelée écrite dans {cible}")


if __name__ == "__main__":
    main()
