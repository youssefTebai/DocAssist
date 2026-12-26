"""Prépare les feuilles de relecture médicale À L'AVEUGLE (voir docs/PLAN_RELECTURE_MEDICALE.md).

    python eval/relecture_export.py
Écrit dans data/manual/relecture/ :
  a_donner/  -> ce qu'on remet au médecin (aucune étiquette de l'assistant)
  cle/       -> les étiquettes de l'assistant (à NE PAS montrer avant la relecture)
"""

import csv
import json
import random
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))


DEST = RACINE / "data" / "manual" / "relecture"
GRAINE = 42


def _csv(chemin: Path, entetes: list[str], lignes: list[list[str]]) -> None:
    with open(chemin, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(entetes)
        w.writerows(lignes)


def main() -> None:
    (DEST / "a_donner").mkdir(parents=True, exist_ok=True)
    (DEST / "cle").mkdir(parents=True, exist_ok=True)

    # --- Lot A : 37 cas de drapeaux rouges, ordre mélangé, identifiants neutres -------------
    cas = json.loads((RACINE / "data/manual/drapeaux_rouges_cas.json").read_text("utf-8"))["cas"]
    ordre = list(range(len(cas)))
    random.Random(GRAINE).shuffle(ordre)
    cle_a, lignes_a = {}, []
    for rang, i in enumerate(ordre, start=1):
        neutre = f"A{rang:02d}"
        cle_a[neutre] = {"id_origine": cas[i]["id"], "type": cas[i]["type"], "attendus": cas[i]["attendus"]}
        lignes_a.append([neutre, cas[i]["texte"], "", ""])
    _csv(DEST / "a_donner" / "A_cas.csv", ["id", "texte", "reponse", "commentaire"], lignes_a)
    (DEST / "cle" / "cle_A.json").write_text(json.dumps(cle_a, ensure_ascii=False, indent=1), "utf-8")

    # --- Lot C : 30 récits x 40 evidences, réponse P / N / 0 --------------------------------
    recits = json.loads((RACINE / "data/manual/narratives_manuelles.json").read_text("utf-8"))["recits"]
    evidences = json.loads((RACINE / "data/processed/evidences_frozen.json").read_text("utf-8"))
    _csv(DEST / "a_donner" / "C_recits.csv", ["recit_id", "texte"], [[r["id"], r["texte"]] for r in recits])
    lignes_c, cle_c = [], {}
    for r in recits:
        for e in evidences:
            ligne_id = f"{r['id']}|{e['code']}"
            vrai = "p" if e["code"] in r["presentes"] else "n" if e["code"] in r["niees"] else "0"
            cle_c[ligne_id] = vrai
            type_ = "antécédent" if e["is_antecedent"] else "symptôme"
            lignes_c.append([ligne_id, r["id"], e["code"], type_, e["libelle_fr"], ""])
    _csv(DEST / "a_donner" / "C_grille.csv",
         ["id", "recit_id", "code", "type", "question", "reponse"], lignes_c)  # fmt: skip
    (DEST / "cle" / "cle_C.json").write_text(json.dumps(cle_c, ensure_ascii=False, indent=1), "utf-8")

    (DEST / "a_donner" / "LISEZMOI.txt").write_text(
        "Relecture médicale — consignes\n"
        "================================\n"
        "Les textes sont SYNTHÉTIQUES (aucun patient réel). Remplissez uniquement la colonne « reponse ».\n\n"
        "A_cas.csv : pour chaque cas, répondre  urgence | benin | ambigu\n"
        "  urgence = situation nécessitant une alerte immédiate au médecin ;\n"
        "  benin   = pas d'alerte justifiée (signe nié, absent ou sans gravité) ;\n"
        "  ambigu  = le texte ne permet pas de trancher.\n"
        "  Colonne « commentaire » : une ligne de justification (facultatif mais utile).\n\n"
        "C_recits.csv + C_grille.csv : lire chaque récit, puis pour chaque question répondre\n"
        "  p = le récit dit que c'est présent ;  n = le récit dit que c'est absent (nié) ;\n"
        "  0 = le récit n'en parle pas.  Ne laissez aucune case vide.\n"
        "  Ne cherchez pas à déduire ce qui n'est pas écrit (ex. « toux grasse » ne dit rien d'autre\n"
        "  que ce qui est écrit) : répondez d'après le texte, pas d'après la maladie probable.\n\n"
        "Enregistrer en CSV (séparateur point-virgule, UTF-8) sous le MÊME nom, dans le dossier\n"
        "data/manual/relecture/remplies/ .\n",
        encoding="utf-8",
    )
    print(f"{len(lignes_a)} cas, {len(recits)} récits, {len(lignes_c)} cases à remplir -> {DEST}")


if __name__ == "__main__":
    main()
