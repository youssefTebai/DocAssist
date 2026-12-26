"""M3 — garde-fou de domaine : coût sur la validation, effet sur des cas hors domaine.

Le garde-fou (minimedassist/domaine.py) exige un signe respiratoire ou ORL présent dans le texte.
Validation uniquement ; le jeu de test (M4) n'est pas relu.
    python eval/m3_hors_domaine.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from minimedassist.data.split import load_split  # noqa: E402
from minimedassist.differential.calibration import apply_temperature  # noqa: E402
from minimedassist.differential.model import logits_of  # noqa: E402
from minimedassist.domaine import signes_du_domaine  # noqa: E402
from minimedassist.nlp.dataset import build_split  # noqa: E402
from minimedassist.serving import charger_pipeline  # noqa: E402

RAPPORTS = RACINE / "eval" / "reports"


def main() -> None:
    cfg = joblib.load(RACINE / "models" / "m3" / "pipeline.joblib")
    codes, classes = cfg["codes"], cfg["classes"]
    recits, val = build_split("val", codes), load_split("val")
    y = np.array([classes.index(p) for p in val["pathology"]])
    etats = np.load(RAPPORTS / "m2" / f"preds_{cfg['extracteur']}_s42.npz")["val"]
    x = np.zeros((len(etats), len(codes) + 2), dtype=np.float32)
    x[:, : len(codes)] = etats == 1
    x[:, -2] = np.array(recits.ages, dtype=np.float32) / 100.0
    x[:, -1] = [1.0 if s == "M" else 0.0 for s in recits.sexes]
    probas = apply_temperature(logits_of(cfg["modele"], x), cfg["temperature"])
    juste, sur = probas.argmax(axis=1) == y, probas.max(axis=1) >= cfg["seuil"]
    domaine = np.array([bool(signes_du_domaine(t)) for t in recits.textes])
    garde = sur & domaine

    pipe = charger_pipeline()
    cas = json.loads((RACINE / "data/manual/hors_domaine_cas.json").read_text("utf-8"))
    manuels = json.loads((RACINE / "data/manual/narratives_manuelles.json").read_text("utf-8"))
    groupes = {
        "hors_domaine": cas["hors_domaine"],
        "dans_le_domaine": cas["dans_le_domaine"],
        "recits_manuels": [r["texte"] for r in manuels["recits"]],
    }
    res = {
        "validation": {
            "n": len(y),
            "sans_garde": {"couverture": float(sur.mean()), "precision": float(juste[sur].mean())},
            "avec_garde": {"couverture": float(garde.mean()), "precision": float(juste[garde].mean())},
            "abstentions_par_pathologie": {
                c: int(((y == i) & ~domaine).sum()) for i, c in enumerate(classes)
            },
        }
    }
    for nom, textes in groupes.items():
        sorties = [pipe.analyser(t, 40, "F") for t in textes]
        res[nom] = {
            "n": len(textes),
            "repond_sans_garde": sum(s.confiance_globale >= cfg["seuil"] for s in sorties),
            "repond_avec_garde": sum(not s.abstention for s in sorties),
            "arretes_par_le_garde": [
                t for t, s in zip(textes, sorties, strict=True) if s.motif_abstention == "hors_domaine"
            ],
            "reponses": [t for t, s in zip(textes, sorties, strict=True) if not s.abstention],
        }
    (RAPPORTS / "m3_hors_domaine.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")  # fmt: skip
    v, h, d, m = (res[k] for k in ("validation", *groupes))
    md = [
        "# M3 — garde-fou de domaine", "",
        "Le système répond seulement si un signe respiratoire ou ORL est présent dans le texte.", "",
        "| Mesure | Sans garde-fou | Avec garde-fou |", "|---|---|---|",
        f"| Cas hors domaine ({h['n']}) recevant un diagnostic (à éviter) | {h['repond_sans_garde']} | {h['repond_avec_garde']} |",
        f"| Cas courts du domaine ({d['n']}) recevant une réponse | {d['repond_sans_garde']} | {d['repond_avec_garde']} |",
        f"| Récits manuels ({m['n']}) recevant une réponse | {m['repond_sans_garde']} | {m['repond_avec_garde']} |",
        f"| Validation ({v['n']}) : couverture | {v['sans_garde']['couverture']:.3f} | {v['avec_garde']['couverture']:.3f} |",
        f"| Validation : précision des réponses | {v['sans_garde']['precision']:.3f} | {v['avec_garde']['precision']:.3f} |",
        "", "Abstentions du garde-fou sur la validation, par pathologie : "
        + ", ".join(f"{c} {n}" for c, n in sorted(v["abstentions_par_pathologie"].items(), key=lambda t: -t[1]) if n) + ".",
        "", "Limites : cas courts et liste de signes écrits par la même IA (résultat optimiste), non relus par un "
        "médecin ; un récit hors domaine qui mentionne une toux passe le garde-fou ; l'évaluation finale M4 a été "
        "faite AVANT ce garde-fou et n'a pas été refaite (jeu de test à usage unique).",
    ]  # fmt: skip
    for titre, cle in (("Hors domaine, encore une réponse", h["reponses"]),
                       ("Du domaine, arrêtés à tort", d["arretes_par_le_garde"] + m["arretes_par_le_garde"])):  # fmt: skip
        md += ["", f"## {titre}", ""] + ([f"- {t}" for t in cle] or ["Aucun."])
    (RAPPORTS / "m3_hors_domaine.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
