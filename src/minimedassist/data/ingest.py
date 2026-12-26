"""Ingestion reproductible : fichiers DDXPlus bruts -> échantillon figé dans data/processed/.

Usage : python -m minimedassist.data.ingest
"""

from pathlib import Path

from minimedassist.data.catalog import load_conditions, load_evidences
from minimedassist.data.fetch import md5_of, verify_file
from minimedassist.data.patients import read_patients_zip
from minimedassist.data.split import (
    DEFAULT_DATA_DIR,
    SEED,
    SPLIT_SIZES,
    make_sample_and_split,
    select_top_pathologies,
    write_frozen,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = _PROJECT_ROOT / "data" / "raw" / "ddxplus"
# Domaine retenu : pneumologie et ORL (noms DDXPlus anglais = clés de jointure).
DOMAINE_RESPIRATOIRE_ORL = [
    "URTI",
    "Viral pharyngitis",
    "Pulmonary embolism",
    "Influenza",
    "Bronchitis",
    "Pneumonia",
    "Acute otitis media",
    "Acute laryngitis",
    "Chronic rhinosinusitis",
    "Acute pulmonary edema",
    "Bronchiectasis",
    "Epiglottitis",
    "Bronchospasm / acute asthma exacerbation",
    "Allergic sinusitis",
    "Acute COPD exacerbation / infection",
]
_EVIDENCES = "release_evidences.json"
_CONDITIONS = "release_conditions.json"
_PATIENTS = "release_validate_patients.zip"


def ingest(
    raw_dir: Path,
    out_dir: Path,
    k: int = 15,
    sizes: dict[str, int] = SPLIT_SIZES,
    seed: int = SEED,
    pathologies: list[str] | None = None,
) -> None:
    """Vérifie les sources, fige l'échantillon et le découpage.

    `pathologies` fixe explicitement les classes ; sinon on prend les k plus fréquentes.
    """
    for nom in (_EVIDENCES, _CONDITIONS, _PATIENTS):
        verify_file(raw_dir / nom, nom)
    evidences = load_evidences(raw_dir / _EVIDENCES)
    conditions = load_conditions(raw_dir / _CONDITIONS)
    patients = read_patients_zip(raw_dir / _PATIENTS, evidences)
    hors_catalogue = sorted(set(patients["pathology"]) - set(conditions))
    if hors_catalogue:
        raise ValueError(f"pathologie(s) absente(s) du catalogue : {', '.join(hors_catalogue)}")
    if pathologies is None:
        pathologies = select_top_pathologies(patients, k)
    else:
        inconnues = sorted(set(pathologies) - set(conditions))
        if inconnues:
            raise ValueError(f"pathologie(s) absente(s) du catalogue : {', '.join(inconnues)}")
    sample = make_sample_and_split(patients, pathologies, sizes, seed)
    write_frozen(sample, md5_of(raw_dir / _PATIENTS), out_dir, seed)


def main() -> None:
    ingest(DEFAULT_RAW_DIR, DEFAULT_DATA_DIR, pathologies=DOMAINE_RESPIRATOIRE_ORL)
    print(f"Échantillon figé écrit dans {DEFAULT_DATA_DIR}")


if __name__ == "__main__":
    main()
