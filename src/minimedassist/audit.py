"""Journal d'audit JSONL : trace chaque analyse SANS conserver le texte (hachage SHA-256)."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from minimedassist.schemas import MedAssistOutput

DECISIONS = {"validee", "rejetee", None}


def journaliser(
    sortie: MedAssistOutput,
    texte: str,
    chemin: Path,
    *,
    decision: str | None = None,
    version_modele: str = "inconnue",
) -> dict:
    if decision not in DECISIONS:
        raise ValueError("décision inconnue : attendu « validee », « rejetee » ou aucune")
    ligne = {
        "horodatage": datetime.now(UTC).isoformat(timespec="seconds"),
        "texte_sha256": hashlib.sha256(texte.encode("utf-8")).hexdigest(),
        "texte_longueur": len(texte),
        "abstention": sortie.abstention,
        "confiance_globale": round(sortie.confiance_globale, 4),
        "pathologie_top1": sortie.differentiel[0].pathologie if sortie.differentiel else None,
        "drapeaux_rouges": [f.regle for f in sortie.drapeaux_rouges],
        "sources_citees": sorted({s.id for d in sortie.differentiel for s in d.sources}),
        "decision_medecin": decision,
        "version_modele": version_modele,
    }
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
    return ligne
