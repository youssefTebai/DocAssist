"""M4 — UNIQUE évaluation finale sur le jeu de test (graine 42, figé à l'ingestion).

Aucun choix n'est fait ici : extracteur, température et seuil viennent de la VALIDATION
(models/m3/pipeline.joblib). Le script refuse de tourner une seconde fois.
    python eval/m4_final.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from minimedassist.data.features import build_features  # noqa: E402
from minimedassist.data.split import SEED, load_split  # noqa: E402
from minimedassist.differential.calibration import apply_temperature  # noqa: E402
from minimedassist.differential.metrics import (  # noqa: E402
    brier_score,
    expected_calibration_error,
    topk_accuracy,
)
from minimedassist.differential.model import logits_of  # noqa: E402
from minimedassist.nlp.dataset import build_split  # noqa: E402
from minimedassist.nlp.metrics import extraction_report  # noqa: E402
from minimedassist.serving import charger_extracteur  # noqa: E402

DATA = RACINE / "data" / "processed"
SORTIE_JSON = RACINE / "eval" / "reports" / "m4_test_final.json"
EXTRACTEURS = ["rules", "tfidf", "w2v", "lstm", "bert", "hybride"]


def _features(etats, ages, sexes, nb):
    x = np.zeros((len(etats), nb + 2), dtype=np.float32)
    x[:, :nb] = etats == 1
    x[:, -2] = np.array(ages, dtype=np.float32) / 100.0
    x[:, -1] = [1.0 if s == "M" else 0.0 for s in sexes]
    return x


def _ic_bootstrap(valeurs: np.ndarray, n_boot: int = 1000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(valeurs)
    moyennes = [valeurs[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return [float(np.percentile(moyennes, 2.5)), float(np.percentile(moyennes, 97.5))]


def main() -> None:
    if SORTIE_JSON.exists():
        sys.exit("Évaluation finale déjà réalisée : le test ne sert qu'une fois. Rapport : "
                 f"{SORTIE_JSON.name}")  # fmt: skip
    cfg = joblib.load(RACINE / "models" / "m3" / "pipeline.joblib")
    codes, classes, modele = cfg["codes"], cfg["classes"], cfg["modele"]
    index = {p: i for i, p in enumerate(classes)}
    test = load_split("test", final_evaluation=True)  # <- seul appel qui lit le test
    y = np.array([index[p] for p in test["pathology"]])
    recits = build_split("test", codes, final_evaluation=True)
    assert recits.row_ids == [int(r) for r in test["row_id"]]

    def evaluer(x, T):
        p = apply_temperature(logits_of(modele, x), T)
        return p, {"top1": topk_accuracy(p, y, 1), "top3": topk_accuracy(p, y, 3),
                   "ece": expected_calibration_error(p, y), "brier": brier_score(p, y)}  # fmt: skip

    _, vraies = evaluer(build_features(test, codes), 1.0)
    res = {"n_test": len(y), "extracteur_deploye": cfg["extracteur"], "temperature": cfg["temperature"],
           "seuil": cfg["seuil"], "evidences_vraies": vraies, "extracteurs": {}}  # fmt: skip
    for nom in EXTRACTEURS:
        try:
            ext = charger_extracteur(nom, codes)
        except (FileNotFoundError, OSError) as e:
            res["extracteurs"][nom] = {"indisponible": str(type(e).__name__)}
            continue
        etats = ext.predict(recits.textes)
        x = _features(etats, recits.ages, recits.sexes, len(codes))
        _, m = evaluer(x, 1.0)
        rep = extraction_report(recits.etats, etats, codes, {})
        res["extracteurs"][nom] = {"differentiel_non_calibre": m,
                                   "extraction": {k: rep[k] for k in ("f1_mentions", "f1_presente", "f1_niee", "f1_detection")}}  # fmt: skip
        if nom == cfg["extracteur"]:
            p, m_cal = evaluer(x, cfg["temperature"])
            conf, juste = p.max(axis=1), p.argmax(axis=1) == y
            reponses = conf >= cfg["seuil"]
            res["pipeline_deploye"] = {
                "calibre": m_cal,
                "couverture": float(reponses.mean()),
                "precision_sur_les_reponses": float(juste[reponses].mean()) if reponses.any() else None,
                "ic95_precision": _ic_bootstrap(juste[reponses].astype(float)) if reponses.any() else None,
                "abstentions": int((~reponses).sum()),
                "exactitude_top1_sans_abstention": float(juste.mean()),
            }
    SORTIE_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd = res.get("pipeline_deploye", {})
    md = ["# M4 — évaluation finale unique sur le jeu de test", "",
          f"Test : {res['n_test']} patients simulés (graine {SEED}), jamais utilisés avant ce script. "
          f"Extracteur, température ({res['temperature']:.3f}) et seuil ({res['seuil']:.3f}) fixés sur la validation.", "",
          "| Entrée du différentiel | Top-1 | Top-3 | ECE | Brier |", "|---|---|---|---|---|",
          "| Vraies evidences | " + " | ".join(f"{vraies[k]:.3f}" for k in ("top1", "top3", "ece", "brier")) + " |"]  # fmt: skip
    for nom, v in res["extracteurs"].items():
        if "differentiel_non_calibre" in v:
            m, e = v["differentiel_non_calibre"], v["extraction"]
            md.append(f"| Extraites par {nom} (F1 extraction {e['f1_mentions']:.3f}) | " + " | ".join(f"{m[k]:.3f}" for k in ("top1", "top3", "ece", "brier")) + " |")
    if pd:
        md += ["", f"## Pipeline déployé ({res['extracteur_deploye']}, calibré, avec abstention)", "",
               f"- Top-1 / Top-3 / ECE / Brier : {pd['calibre']['top1']:.3f} / {pd['calibre']['top3']:.3f} / {pd['calibre']['ece']:.4f} / {pd['calibre']['brier']:.4f}",
               f"- Couverture au seuil de validation : {pd['couverture']:.1%} ({pd['abstentions']} abstentions)",
               f"- Précision sur les cas répondus : {pd['precision_sur_les_reponses']:.3f} (IC95 % bootstrap {pd['ic95_precision'][0]:.3f} – {pd['ic95_precision'][1]:.3f})"]  # fmt: skip
    (RACINE / "eval" / "reports" / "m4_test_final.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
