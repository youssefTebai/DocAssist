"""M3 — de l'extraction au différentiel : propagation des erreurs, calibration, abstention.

Le différentiel est appris sur les VRAIES evidences (train) et appliqué aux evidences EXTRAITES.
Température et seuil d'abstention sont choisis sur la VALIDATION (jamais le test).
    python eval/m3_pipeline.py     (après eval/m2_extraction.py train ... et report)
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from minimedassist.abstention import choisir_seuil, courbe_couverture_precision  # noqa: E402
from minimedassist.data.features import build_features, load_frozen_evidences  # noqa: E402
from minimedassist.data.split import SEED, load_split  # noqa: E402
from minimedassist.differential.calibration import apply_temperature, fit_temperature  # noqa: E402
from minimedassist.differential.metrics import (  # noqa: E402
    brier_score,
    expected_calibration_error,
    topk_accuracy,
)
from minimedassist.differential.model import logits_of, train_logreg, tune_C  # noqa: E402
from minimedassist.nlp.dataset import build_split  # noqa: E402

DATA = RACINE / "data" / "processed"
M2 = RACINE / "eval" / "reports" / "m2"
PRECISION_CIBLE = 0.95  # fixée AVANT de regarder les résultats
ORDRE = ["rules", "tfidf", "w2v", "lstm", "bert", "hybride"]


def _features(etats, ages, sexes, nb):
    x = np.zeros((len(etats), nb + 2), dtype=np.float32)
    x[:, :nb] = (etats == 1)
    x[:, -2] = np.array(ages, dtype=np.float32) / 100.0
    x[:, -1] = [1.0 if s == "M" else 0.0 for s in sexes]
    return x


def _metrics(probs, y):
    return {"top1": topk_accuracy(probs, y, 1), "top3": topk_accuracy(probs, y, 3),
            "ece": expected_calibration_error(probs, y), "brier": brier_score(probs, y)}  # fmt: skip


def main() -> None:
    manifeste = json.loads((DATA / "split_manifest.json").read_text(encoding="utf-8"))
    pathologies = manifeste["pathologies"]
    index = {p: i for i, p in enumerate(pathologies)}
    codes = load_frozen_evidences(DATA / "evidences_frozen.json")
    train, val = load_split("train", data_dir=DATA), load_split("val", data_dir=DATA)
    y_tr = np.array([index[p] for p in train["pathology"]])
    y_val = np.array([index[p] for p in val["pathology"]])
    x_tr, x_val = build_features(train, codes), build_features(val, codes)
    C = tune_C(x_tr, y_tr, x_val, y_val)
    modele = train_logreg(x_tr, y_tr, C, SEED)
    recits = build_split("val", codes)
    assert recits.row_ids == [int(r) for r in val["row_id"]]

    def probs_de(x):
        return apply_temperature(logits_of(modele, x), 1.0)

    res = {"C": C, "n_val": len(y_val), "evidences_vraies": _metrics(probs_de(x_val), y_val)}
    res["etiquettes_des_recits"] = _metrics(
        probs_de(_features(recits.etats, recits.ages, recits.sexes, len(codes))), y_val
    )  # perte due aux evidences omises du récit (P_OMISSION) : plafond de toute extraction
    res["extracteurs"] = {}
    rapport_m2 = json.loads((RACINE / "eval/reports/m2_extraction.json").read_text(encoding="utf-8"))
    logits_par = {}
    for nom in ORDRE:
        f = sorted(M2.glob(f"preds_{nom}_s*.npz"))
        if not f:
            continue
        etats = np.load(f[0])["val"]
        x = _features(etats, recits.ages, recits.sexes, len(codes))
        logits_par[nom] = logits_of(modele, x)
        res["extracteurs"][nom] = _metrics(probs_de(x), y_val)
    deploye = rapport_m2["meilleur_sur_validation"]
    lg = logits_par[deploye]
    T = fit_temperature(lg, y_val)
    p_cal = apply_temperature(lg, T)
    conf, juste = p_cal.max(axis=1), p_cal.argmax(axis=1) == y_val
    seuil = choisir_seuil(conf, juste, PRECISION_CIBLE)
    res["deploye"] = {
        "extracteur": deploye, "temperature": T, "avant_calibration": _metrics(apply_temperature(lg, 1.0), y_val),
        "apres_calibration": _metrics(p_cal, y_val), "abstention": seuil,
        "courbe": [p for p in courbe_couverture_precision(conf, juste)][:: max(1, len(set(conf)) // 25)],
    }  # fmt: skip
    (RACINE / "eval/reports/m3_pipeline.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    md = ["# M3 — extraction → différentiel → abstention (validation)", "",
          f"Différentiel appris sur les vraies evidences (C = {C}) puis appliqué aux evidences extraites.", "",
          "| Entrée du différentiel | Top-1 | Top-3 | ECE | Brier |", "|---|---|---|---|---|"]  # fmt: skip
    md.append("| Vraies evidences (M1) | " + " | ".join(f"{res['evidences_vraies'][k]:.3f}" for k in ("top1", "top3", "ece", "brier")) + " |")
    md.append("| Étiquettes des récits (evidences omises perdues) | " + " | ".join(f"{res['etiquettes_des_recits'][k]:.3f}" for k in ("top1", "top3", "ece", "brier")) + " |")
    for nom, m in res["extracteurs"].items():
        md.append(f"| Extraites par {nom} | " + " | ".join(f"{m[k]:.3f}" for k in ("top1", "top3", "ece", "brier")) + " |")
    a = res["deploye"]
    md += ["", f"## Extracteur déployé (meilleur F1 sur la validation) : **{deploye}**", "",
           f"- Température (ajustée sur la validation) : {T:.3f} ; ECE {a['avant_calibration']['ece']:.4f} → {a['apres_calibration']['ece']:.4f} ; Brier {a['avant_calibration']['brier']:.4f} → {a['apres_calibration']['brier']:.4f}",  # noqa: E501
           f"- Cible de précision (fixée à l'avance) : {PRECISION_CIBLE}",
           f"- Seuil d'abstention : {a['abstention']['seuil']:.3f} ; couverture {a['abstention']['couverture']:.3f} ; précision {a['abstention']['precision']}"]  # fmt: skip
    (RACINE / "eval/reports/m3_pipeline.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RACINE / "models" / "m3").mkdir(parents=True, exist_ok=True)
    joblib.dump({"modele": modele, "temperature": float(T), "seuil": float(a["abstention"]["seuil"]),
                 "extracteur": deploye, "classes": pathologies, "codes": codes},
                RACINE / "models" / "m3" / "pipeline.joblib")  # fmt: skip
    print("\n".join(md))


if __name__ == "__main__":
    main()
