"""Échantillon stratifié, découpage figé train/val/test et verrou du jeu de test."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
SPLIT_SIZES = {"train": 14000, "val": 3000, "test": 3000}
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"
CSV_NAME = "patients_sample.csv"
MANIFEST_NAME = "split_manifest.json"
_COLUMNS = ["row_id", "split", "age", "sex", "pathology", "evidences", "n_nonbinary"]
_MIN_PAR_PATHOLOGIE = 3


def select_top_pathologies(df: pd.DataFrame, k: int = 15) -> list[str]:
    """Les k pathologies les plus fréquentes (égalités départagées par le nom)."""
    comptes = df["pathology"].value_counts()
    ordre = sorted(comptes.items(), key=lambda item: (-item[1], item[0]))
    return [nom for nom, _ in ordre[:k]]


def make_sample_and_split(
    df: pd.DataFrame,
    pathologies: list[str],
    sizes: dict[str, int] = SPLIT_SIZES,
    seed: int = SEED,
) -> pd.DataFrame:
    """Échantillon stratifié par pathologie puis découpage ; ajoute la colonne `split`."""
    manquantes = sorted(set(pathologies) - set(df["pathology"]))
    if manquantes:
        raise ValueError(f"pathologie(s) absente(s) des données : {', '.join(manquantes)}")
    sub = df[df["pathology"].isin(pathologies)]
    total = sum(sizes.values())
    if len(sub) < total:
        raise ValueError(
            f"L'effectif disponible ({len(sub)}) est inférieur à la taille demandée ({total})."
        )
    comptes = sub["pathology"].value_counts()
    rares = sorted(comptes[comptes < _MIN_PAR_PATHOLOGIE].index)
    if rares:
        raise ValueError(f"pathologie trop rare (moins de 3 patients) : {', '.join(rares)}")
    try:
        if total == len(sub):
            sample = sub
        else:
            sample, _ = train_test_split(
                sub, train_size=total, stratify=sub["pathology"], random_state=seed
            )
        reste, test = train_test_split(
            sample, test_size=sizes["test"], stratify=sample["pathology"], random_state=seed
        )
        train, val = train_test_split(
            reste, test_size=sizes["val"], stratify=reste["pathology"], random_state=seed
        )
    except ValueError as e:
        raise ValueError(
            "Découpage impossible : une pathologie est trop rare dans l'échantillon pour être "
            "répartie entre les trois jeux."
        ) from e
    parts = [d.assign(split=nom) for nom, d in (("train", train), ("val", val), ("test", test))]
    return pd.concat(parts).sort_values("row_id").reset_index(drop=True)


def _to_text_frame(sample: pd.DataFrame) -> pd.DataFrame:
    out = sample[_COLUMNS].copy()
    out["evidences"] = out["evidences"].map("|".join)
    return out.astype(str)


def _digest(text_frame: pd.DataFrame) -> str:
    return hashlib.sha256(text_frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def write_frozen(
    sample: pd.DataFrame, source_md5: str, out_dir: Path, seed: int = SEED
) -> None:
    """Écrit l'échantillon (CSV) et le manifeste (graine, md5 source, empreintes sha256)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    texte = _to_text_frame(sample)
    texte.to_csv(out_dir / CSV_NAME, index=False, lineterminator="\n")
    manifeste = {
        "seed": seed,
        "source_md5": source_md5,
        "pathologies": sorted(set(sample["pathology"])),
        "sizes": {nom: int((sample["split"] == nom).sum()) for nom in SPLIT_SIZES},
        "sha256": {nom: _digest(texte[texte["split"] == nom]) for nom in SPLIT_SIZES},
    }
    (out_dir / MANIFEST_NAME).write_text(
        json.dumps(manifeste, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )


def load_split(
    name: str, *, final_evaluation: bool = False, data_dir: Path = DEFAULT_DATA_DIR
) -> pd.DataFrame:
    """Charge un split figé après contrôle d'intégrité. Le test exige `final_evaluation=True`."""
    if name not in SPLIT_SIZES:
        raise ValueError(f"Nom de split inconnu : {name}")
    if name == "test" and not final_evaluation:
        raise PermissionError(
            "Le jeu de test est verrouillé : il n'est lisible que pour l'évaluation finale "
            "(final_evaluation=True), une seule fois, en fin de projet."
        )
    manifeste = json.loads((data_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    texte = pd.read_csv(data_dir / CSV_NAME, dtype=str, keep_default_na=False)
    part = texte[texte["split"] == name]
    if _digest(part) != manifeste["sha256"][name]:
        raise ValueError(f"Contrôle d'intégrité échoué pour le split {name} : fichier modifié.")
    df = part.copy()
    for col in ("row_id", "age", "n_nonbinary"):
        df[col] = df[col].astype(int)
    df["evidences"] = df["evidences"].map(lambda s: s.split("|") if s else [])
    return df.sort_values("row_id").reset_index(drop=True)
