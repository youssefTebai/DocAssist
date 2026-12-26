"""M3 — recherche de sources (BM25 sur Wikipédia FR) : trois mesures reproductibles, validation uniquement.

1. hit@k de PAGE : la requête = termes des evidences PRÉSENTES du patient (vraies evidences) ;
   la bonne page est-elle dans les k premières ? (mesure si la source « parle » de la pathologie)
2. couverture : part des diagnostics de tête pour lesquels le pipeline produit ≥ 1 argument sourcé ;
3. intégrité : toute phrase citée est retrouvée mot pour mot dans son passage (verifier_citation).
    python eval/m3_retrieval.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from minimedassist.data.catalog import load_conditions, load_evidences  # noqa: E402
from minimedassist.data.features import build_features  # noqa: E402
from minimedassist.data.split import load_split  # noqa: E402
from minimedassist.differential.calibration import apply_temperature  # noqa: E402
from minimedassist.differential.model import logits_of  # noqa: E402
from minimedassist.pipeline import MedAssistPipeline  # noqa: E402
from minimedassist.sources.corpus import charger_corpus  # noqa: E402
from minimedassist.sources.queries import TERMES  # noqa: E402
from minimedassist.sources.retrieval import BM25, verifier_citation  # noqa: E402

N_ECHANTILLON = 600  # patients de validation, tirage déterministe (graine 42)


def main() -> None:
    cfg = joblib.load(RACINE / "models" / "m3" / "pipeline.joblib")
    codes, classes = cfg["codes"], cfg["classes"]
    brut = RACINE / "data" / "raw" / "ddxplus"
    catalogue = load_evidences(brut / "release_evidences.json")
    conditions = load_conditions(brut / "release_conditions.json")
    wiki = RACINE / "data" / "raw" / "wikipedia"
    index = json.loads((wiki / "index.json").read_text("utf-8"))
    pages = {i["pathologie"]: i["slug"] for i in index}
    corpus = charger_corpus(wiki)
    moteur = BM25(corpus)
    pipe = MedAssistPipeline(
        extracteur=None, codes=codes, catalogue={c: catalogue[c] for c in codes}, classes=classes,
        modele=cfg["modele"], temperature=cfg["temperature"], seuil=cfg["seuil"], moteur=moteur,
        pages=pages, noms_fr={c.name: c.name_fr or c.name for c in conditions.values()},
    )  # fmt: skip
    val = load_split("val")
    x = build_features(val, codes)
    rng = np.random.default_rng(42)
    choix = rng.choice(len(x), size=min(N_ECHANTILLON, len(x)), replace=False)
    etats_vrais = x[:, : len(codes)].astype(int)  # 1 = présente
    top1 = apply_temperature(logits_of(cfg["modele"], x), cfg["temperature"]).argmax(axis=1)

    hit1 = hit3 = n_req = 0
    couverts = phrases = verifiees = 0
    par_patho: dict[str, list[int]] = {}
    for i in choix:
        vraie = val["pathology"].iloc[i] if hasattr(val["pathology"], "iloc") else val["pathology"][i]
        termes = [TERMES[c] for c, e in zip(codes, etats_vrais[i]) if e == 1]
        if termes:
            n_req += 1
            res = moteur.rechercher(" ".join(termes), k=30)
            ordre: list[str] = []
            for p, _ in res:
                slug = p.id.split("#")[0]
                if slug not in ordre:
                    ordre.append(slug)
            attendu = pages.get(vraie)
            h1 = int(bool(ordre) and ordre[0] == attendu)
            h3 = int(attendu in ordre[:3])
            hit1, hit3 = hit1 + h1, hit3 + h3
            par_patho.setdefault(vraie, []).append(h1)
        etats = np.where(etats_vrais[i] == 1, 1, 0)
        pour, _, sources = pipe._justifier(classes[int(top1[i])], etats)
        couverts += int(bool(pour and sources))
        for arg in pour:
            phrase = arg.split("« ", 1)[1].rsplit(" »", 1)[0]
            phrases += 1
            ids = {s.id for s in sources}
            verifiees += int(any(verifier_citation(p, phrase) for p in corpus if p.id in ids))
    n = len(choix)
    res = {
        "n_patients": int(n), "n_avec_requete": n_req,
        "hit_at_1_page": hit1 / n_req, "hit_at_3_page": hit3 / n_req,
        "hit_at_1_par_pathologie": {k: float(np.mean(v)) for k, v in sorted(par_patho.items())},
        "couverture_arguments_sources": couverts / n,
        "phrases_citees": phrases, "phrases_verifiees_mot_pour_mot": verifiees,
        "pages_courtes": {i["pathologie"]: i.get("mots") for i in index},
    }  # fmt: skip
    (RACINE / "eval/reports/m3_retrieval.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# M3 — recherche de sources (Wikipédia FR, BM25), validation", "",
          f"Échantillon : {n} patients de validation (graine 42), vraies evidences en entrée.", "",
          f"- hit@1 de page (requête = evidences présentes) : **{res['hit_at_1_page']:.3f}**",
          f"- hit@3 de page : **{res['hit_at_3_page']:.3f}**",
          f"- Diagnostics de tête avec ≥ 1 argument sourcé : **{res['couverture_arguments_sources']:.3f}**",
          f"- Phrases citées retrouvées mot pour mot dans leur passage : {verifiees} / {phrases}", "",
          "| Pathologie | hit@1 de page |", "|---|---|"]  # fmt: skip
    md += [f"| {k} | {v:.2f} |" for k, v in res["hit_at_1_par_pathologie"].items()]
    md += ["", "Lecture : le hit@k de page est volontairement exigeant (la requête n'utilise que les evidences, "
           "sans nom de maladie) et il est **faible** : BM25 sur Wikipédia ne sait pas retrouver la maladie à "
           "partir des signes. Le pipeline ne s'en sert pas pour diagnostiquer : la page est imposée par le "
           "différentiel, et BM25 ne sert qu'à retrouver, DANS cette page, une phrase qui mentionne le signe. "
           "Les mesures qui engagent le pipeline sont la couverture et l'intégrité des citations. "
           "Wikipédia reste une encyclopédie, pas une recommandation clinique."]  # fmt: skip
    (RACINE / "eval/reports/m3_retrieval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
