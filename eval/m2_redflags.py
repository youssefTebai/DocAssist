"""M2 — drapeaux rouges : rappel sur urgences, fausses alertes sur cas bénins, cas ambigus.
Les règles sont déterministes ; le jeu de cas est écrit à la main (30+ cas), il n'est pas le test.
Mesure aussi l'effet de l'élargissement de RF03 (24/12/2026) sur les récits de validation."""

import dataclasses
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from minimedassist import redflags  # noqa: E402
from minimedassist.data.split import load_split  # noqa: E402
from minimedassist.nlp.dataset import build_split  # noqa: E402
from minimedassist.redflags import detecter  # noqa: E402

CAS = RACINE / "data" / "manual" / "drapeaux_rouges_cas.json"


def evaluer() -> dict:
    cas = json.loads(CAS.read_text(encoding="utf-8"))["cas"]
    lignes = []
    for c in cas:
        trouves = sorted({f.regle for f in detecter(c["texte"])})
        ambigu = any("ambig" in f.signe for f in detecter(c["texte"]))
        lignes.append({**c, "trouves": trouves, "ambigu": ambigu})
    urg = [x for x in lignes if x["type"] == "urgence"]
    ben = [x for x in lignes if x["type"] == "benin"]
    amb = [x for x in lignes if x["type"] == "ambigu"]
    rappel = sum(set(x["attendus"]) <= set(x["trouves"]) for x in urg) / len(urg)
    exact = sum(set(x["attendus"]) == set(x["trouves"]) for x in urg) / len(urg)
    fausses = sum(bool(x["trouves"]) for x in ben) / len(ben)
    amb_ok = sum(set(x["attendus"]) <= set(x["trouves"]) and x["ambigu"] for x in amb) / len(amb)
    return {
        "n": {"urgence": len(urg), "benin": len(ben), "ambigu": len(amb)},
        "rappel_urgences": rappel,
        "urgences_resultat_exact": exact,
        "taux_fausses_alertes_benins": fausses,
        "ambigus_signales_prudemment": amb_ok,
        "echecs": [x for x in lignes if (x["type"] == "urgence" and not set(x["attendus"]) <= set(x["trouves"]))
                   or (x["type"] == "benin" and x["trouves"])
                   or (x["type"] == "ambigu" and not (set(x["attendus"]) <= set(x["trouves"]) and x["ambigu"]))],
    }


def _rf03(textes: list[str], variantes: bool) -> list[bool]:
    """RF03 seule, avec ou sans la combinaison ajoutée."""
    regle = next(x for x in redflags.REGLES if x.id == "RF03_EMBOLIE_SUSPECTE")
    toutes = redflags.REGLES
    redflags.REGLES = (regle if variantes else dataclasses.replace(regle, variantes=()),)
    try:
        return [bool(detecter(t)) for t in textes]
    finally:
        redflags.REGLES = toutes


def effet_rf03() -> dict:
    codes = [e["code"] for e in json.loads(
        (RACINE / "data/processed/evidences_frozen.json").read_text("utf-8"))]  # fmt: skip
    embolie = (load_split("val")["pathology"] == "Pulmonary embolism").tolist()
    val = build_split("val", codes).textes
    manuels = json.loads((RACINE / "data/manual/narratives_manuelles.json").read_text("utf-8"))["recits"]
    hors = json.loads((RACINE / "data/manual/hors_domaine_cas.json").read_text("utf-8"))["hors_domaine"]
    groupes = {
        "Validation, embolies": [t for t, e in zip(val, embolie, strict=True) if e],
        "Validation, autres maladies": [t for t, e in zip(val, embolie, strict=True) if not e],
        "Récits manuels": [r["texte"] for r in manuels],
        "Récits hors domaine": hors,
    }
    return {
        nom: {"n": len(t), "avant": sum(_rf03(t, False)), "apres": sum(_rf03(t, True))}
        for nom, t in groupes.items()
    }


def main() -> None:
    r = evaluer()
    r["effet_rf03"] = effet_rf03()
    sortie = RACINE / "eval" / "reports"
    sortie.mkdir(parents=True, exist_ok=True)
    (sortie / "m2_redflags.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# M2 — drapeaux rouges (règles déterministes)", "",
          f"Cas : {r['n']['urgence']} urgences, {r['n']['benin']} bénins/niés, {r['n']['ambigu']} ambigus "
          "(écrits à la main par l'assistant ; règles à valider par un médecin).", "",
          f"- Rappel sur les urgences (toutes les règles attendues déclenchées) : **{r['rappel_urgences']:.2f}**",
          f"- Résultat exact (ni manque ni alerte en trop) : {r['urgences_resultat_exact']:.2f}",
          f"- Fausses alertes sur les cas bénins : **{r['taux_fausses_alertes_benins']:.2f}**",
          f"- Cas ambigus signalés prudemment : {r['ambigus_signales_prudemment']:.2f}", "", "Première passe (avant correction d'une règle) : rappel 0,95 ; l'échec U05 (opération « de la "
          "hanche il y a… ») a conduit à élargir un motif : les chiffres ci-dessous sont donc optimistes, "
          "les règles ayant été ajustées sur ce même jeu.", "", "## Échecs", ""]
    md += [f"- {x['id']} ({x['type']}) attendu {x['attendus']} / trouvé {x['trouves']} : {x['texte']}" for x in r["echecs"]] or ["Aucun."]
    md += ["", "## Élargissement de RF03 (24/12/2026)", "",
           "Ajout : douleur à l'inspiration + essoufflement + facteur de risque. Récits où RF03 se déclenche :", "",
           "| Jeu | Récits | Avant | Après |", "|---|---|---|---|"]
    md += [f"| {k} | {v['n']} | {v['avant']} | {v['apres']} |" for k, v in r["effet_rf03"].items()]
    (sortie / "m2_redflags.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
