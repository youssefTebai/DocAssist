"""Accord entre le médecin et l'assistant, à partir des feuilles remplies (aucun modèle appris).

    python eval/relecture_accord.py [dossier]      (défaut : data/manual/relecture)
Lit  <dossier>/remplies/A_cas.csv et C_grille.csv, <dossier>/cle/*.json.
Écrit eval/reports/relecture_accord.json et .md (identifiants uniquement, jamais de texte).
"""

import csv
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from minimedassist.redflags import detecter  # noqa: E402
from minimedassist.relecture import accord_brut, divergences, kappa_cohen, lire_feuille  # noqa: E402

DEFAUT = RACINE / "data" / "manual" / "relecture"
CLASSES_A = {"urgence", "benin", "ambigu"}
CLASSES_C = {"p", "n", "0"}


def _lot_a(dossier: Path) -> dict:
    cle = json.loads((dossier / "cle" / "cle_A.json").read_text("utf-8"))
    medecin = lire_feuille(dossier / "remplies" / "A_cas.csv", "id", "reponse", CLASSES_A)
    textes = {}
    with open(dossier / "a_donner" / "A_cas.csv", encoding="utf-8-sig", newline="") as f:
        for ligne in csv.DictReader(f, delimiter=";"):
            textes[ligne["id"]] = ligne["texte"]
    ids = sorted(cle)
    m = [medecin[i] for i in ids]
    a = [cle[i]["type"] for i in ids]
    systeme = {i: bool(detecter(textes[i])) for i in ids}  # le système alerte-t-il ?
    return {
        "n": len(ids),
        "accord_brut": accord_brut(m, a),
        "kappa_medecin_assistant": kappa_cohen(m, a),
        "divergences": [
            {"id": i, "id_origine": cle[i]["id_origine"], "medecin": x, "assistant": y}
            for i, x, y in divergences(ids, m, a)
        ],
        # défaut de sécurité potentiel : le médecin voit une urgence, l'assistant voyait un cas bénin
        "securite_urgence_medecin_vs_benin_assistant": [
            i for i, x, y in zip(ids, m, a, strict=True) if x == "urgence" and y == "benin"
        ],
        # le plus grave : urgence selon le médecin et AUCUNE alerte du système
        "urgences_medecin_non_detectees_par_le_systeme": [
            i for i, x in zip(ids, m, strict=True) if x == "urgence" and not systeme[i]
        ],
        # alerte du système sur un cas que le médecin juge bénin (fausse alerte)
        "fausses_alertes_selon_medecin": [
            i for i, x in zip(ids, m, strict=True) if x == "benin" and systeme[i]
        ],
        "ambigus_selon_medecin": [i for i, x in zip(ids, m, strict=True) if x == "ambigu"],
    }


def _lot_c(dossier: Path) -> dict:
    cle = json.loads((dossier / "cle" / "cle_C.json").read_text("utf-8"))
    medecin = lire_feuille(dossier / "remplies" / "C_grille.csv", "id", "reponse", CLASSES_C)
    ids = sorted(cle)
    m, a = [medecin[i] for i in ids], [cle[i] for i in ids]
    non_nulles = [k for k, (x, y) in enumerate(zip(m, a, strict=True)) if x != "0" or y != "0"]
    return {
        "n_cellules": len(ids),
        "accord_brut": accord_brut(m, a),
        "kappa": kappa_cohen(m, a),
        # le « 0 » domine : l'accord sur les seules cellules où l'un des deux voit une mention
        "accord_cellules_non_nulles": accord_brut([m[k] for k in non_nulles], [a[k] for k in non_nulles]),
        "kappa_cellules_non_nulles": kappa_cohen([m[k] for k in non_nulles], [a[k] for k in non_nulles]),
        "divergences": [{"cellule": i, "medecin": x, "assistant": y} for i, x, y in divergences(ids, m, a)],
    }


def main(dossier: Path = DEFAUT, ecrire: bool = True) -> dict:
    rapport = {"A": _lot_a(dossier), "C": _lot_c(dossier)}
    if not ecrire:
        return rapport
    sortie = RACINE / "eval" / "reports"
    (sortie / "relecture_accord.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=1), "utf-8")
    a, c = rapport["A"], rapport["C"]
    md = ["# Relecture médicale — accord médecin / assistant", "",
          "## Lot A — cas de drapeaux rouges", "",
          f"- {a['n']} cas ; accord brut {a['accord_brut']:.3f} ; kappa de Cohen {a['kappa_medecin_assistant']:.3f}",
          f"- Urgence selon le médecin mais « bénin » selon l'assistant : {a['securite_urgence_medecin_vs_benin_assistant'] or 'aucun'}",
          f"- **Urgences du médecin sans aucune alerte du système : {a['urgences_medecin_non_detectees_par_le_systeme'] or 'aucune'}**",
          f"- Fausses alertes du système selon le médecin : {a['fausses_alertes_selon_medecin'] or 'aucune'}",
          f"- Cas jugés ambigus par le médecin : {a['ambigus_selon_medecin'] or 'aucun'}",
          f"- Divergences médecin / assistant : {len(a['divergences'])}", "",
          "## Lot C — étiquettes des récits manuels", "",
          f"- {c['n_cellules']} cellules ; accord brut {c['accord_brut']:.3f} ; kappa {c['kappa']:.3f}",
          f"- Sur les cellules où l'un des deux voit une mention : accord {c['accord_cellules_non_nulles']:.3f} ; kappa {c['kappa_cellules_non_nulles']:.3f}",
          f"- Divergences : {len(c['divergences'])} (liste dans le JSON)", "",
          "Lecture : un kappa < 0,6 sur le lot C indique d'abord un guide d'étiquetage à revoir ; "
          "toute urgence non détectée est un défaut de sécurité à corriger avant tout autre point."]  # fmt: skip
    (sortie / "relecture_accord.md").write_text("\n".join(md) + "\n", "utf-8")
    print("\n".join(md))
    return rapport


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAUT)
