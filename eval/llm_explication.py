"""Explication par LLM local (Ollama) : textes acceptés par le contrôle, motifs de refus, durée.

Deux jeux : les 30 récits manuels, qui ont servi à mettre au point la consigne et le contrôle
(chiffre optimiste), et 30 récits de validation tirés au sort, jamais montrés au LLM avant.
Un premier tirage (24/28, rapport du commit précédent) a révélé un défaut du contrôle ; après
correction, la mesure porte sur un second tirage, sans récit commun avec le premier.
« Accepté » veut dire « aucun écart détecté », pas « texte vérifié par un médecin ».
    python eval/llm_explication.py [--jeu manuels|validation] [--n 30]
"""

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # comme l'application : la carte reste au LLM

from minimedassist import llm  # noqa: E402
from minimedassist.nlp.dataset import build_split  # noqa: E402
from minimedassist.serving import charger_pipeline  # noqa: E402

RAPPORT = RACINE / "eval" / "reports" / "llm_explication"
TITRES = {
    "manuels": "Récits manuels (ont servi à la mise au point : chiffre optimiste)",
    "validation": "Récits de validation tirés au sort (second tirage, graine 42, jamais vus avant)",
}


def cas(jeu: str, n: int, codes: list[str]) -> list[tuple]:
    if jeu == "manuels":  # âge et sexe absents du fichier : 40 ans, F
        fichier = RACINE / "data/manual/narratives_manuelles.json"
        recits = json.loads(fichier.read_text("utf-8"))["recits"][:n]
        return [(r["id"], r["texte"], 40, "F") for r in recits]
    val = build_split("val", codes)
    indices = random.Random(42).sample(range(len(val.textes)), 30 + n)[30:]  # second tirage
    return [(f"V{i}", val.textes[i], int(val.ages[i]), val.sexes[i]) for i in indices]


def mesurer(pipe, jeu: str, n: int) -> dict:
    lignes, autres = [], list(pipe.noms_fr.values())
    for nom, recit, age, sexe in cas(jeu, n, pipe.codes):
        sortie = pipe.analyser(recit, age, sexe)
        if sortie.abstention:
            lignes.append({"id": nom, "statut": "abstention"})
            continue
        debut = time.perf_counter()
        texte = llm._generer(llm.consigne(sortie), llm.faits(sortie))
        ligne = {"id": nom, "secondes": round(time.perf_counter() - debut, 1),
                 "faits": llm.faits(sortie), "texte": texte}  # fmt: skip
        try:
            llm.controler(texte, sortie, autres)
            ligne["statut"] = "accepte"
        except llm.ExplicationRefusee as e:
            ligne |= {"statut": "refuse", "motif": str(e)}
        lignes.append(ligne)
        print(nom, ligne["secondes"], ligne["statut"], ligne.get("motif", ""), flush=True)
    durees = [x["secondes"] for x in lignes if "secondes" in x]
    return {
        "modele": llm.MODELE,
        "n": len(durees),
        "abstentions": len(lignes) - len(durees),
        "acceptes": sum(x["statut"] == "accepte" for x in lignes),
        "duree_mediane_s": statistics.median(durees),
        "duree_max_s": max(durees),
        "details": lignes,
    }


def rapport(res: dict) -> str:
    md = ["# Explication par LLM local (Ollama)", "",
          "« Accepté » veut dire qu'aucun écart n'a été détecté par mots-clés. "
          "Aucun médecin n'a relu ces textes."]  # fmt: skip
    for jeu, titre in TITRES.items():
        if not (r := res.get(jeu)):
            continue
        refus = [x for x in r["details"] if x["statut"] == "refuse"]
        bons = [x for x in r["details"] if x["statut"] == "accepte"]
        md += ["", f"## {titre}", "",
               f"Modèle `{r['modele']}`, température 0. {r['n']} récits avec un différentiel, "
               f"{r['abstentions']} abstention(s) du système (pas d'appel au LLM).", "",
               f"- Textes acceptés par le contrôle : **{r['acceptes']} / {r['n']}**",
               f"- Durée : médiane **{r['duree_mediane_s']:.0f} s**, "
               f"maximum {r['duree_max_s']:.0f} s", "", "Refus :", ""]  # fmt: skip
        md += [f"- {x['id']} : {x['motif']}" for x in refus] or ["- aucun"]
        md += ["", "Trois premiers textes acceptés :", ""]
        md += [f"> {x['texte']}\n" for x in bons[:3]]
    return "\n".join(md).rstrip() + "\n"


def main() -> None:
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--jeu", choices=list(TITRES), default="validation")
    analyseur.add_argument("--n", type=int, default=30)
    args = analyseur.parse_args()
    fichier = RAPPORT.with_suffix(".json")
    res = json.loads(fichier.read_text("utf-8")) if fichier.exists() else {}
    res = {k: v for k, v in res.items() if k in TITRES}
    res[args.jeu] = r = mesurer(charger_pipeline(), args.jeu, args.n)
    fichier.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    RAPPORT.with_suffix(".md").write_text(rapport(res), encoding="utf-8")
    print(f"{args.jeu} : acceptes {r['acceptes']}/{r['n']} ; mediane {r['duree_mediane_s']} s")


if __name__ == "__main__":
    main()
