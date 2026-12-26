"""Catalogue des evidences et des pathologies de DDXPlus."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Evidence:
    code: str
    libelle_fr: str | None
    libelle_en: str
    is_antecedent: bool
    binary: bool


@dataclass(frozen=True)
class Condition:
    """`name` est le nom anglais, clé de jointure avec la colonne PATHOLOGY des patients."""

    name: str
    name_fr: str | None


def _charger_dict(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Fichier {path.name} : structure inattendue (objet JSON attendu).")
    return data


def load_evidences(path: Path) -> dict[str, Evidence]:
    result: dict[str, Evidence] = {}
    for code, raw in _charger_dict(path).items():
        try:
            result[code] = Evidence(
                code=code,
                libelle_fr=raw.get("question_fr"),
                libelle_en=raw["question_en"],
                is_antecedent=bool(raw["is_antecedent"]),
                binary=raw["data_type"] == "B",
            )
        except (KeyError, AttributeError, TypeError) as e:
            raise ValueError(f"Evidence {code} : structure inattendue (champ manquant).") from e
    return result


def load_conditions(path: Path) -> dict[str, Condition]:
    result: dict[str, Condition] = {}
    for key, raw in _charger_dict(path).items():
        try:
            name = raw["cond-name-eng"]
            fr = raw.get("cond-name-fr")
        except (KeyError, AttributeError, TypeError) as e:
            raise ValueError(f"Pathologie {key} : structure inattendue (champ manquant).") from e
        if name in result:
            raise ValueError(f"Nom de pathologie en double : {name}")
        result[name] = Condition(name=name, name_fr=fr)
    return result
