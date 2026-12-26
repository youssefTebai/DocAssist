"""M1 — évaluation reproductible du différentiel sur la VALIDATION (le test n'est jamais lu).

Usage : python eval/m1_baseline.py
Produit : eval/reports/m1_validation.json et eval/reports/m1_validation.md
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from minimedassist.data.features import build_features, load_frozen_evidences
from minimedassist.data.split import DEFAULT_DATA_DIR, SEED, load_split
from minimedassist.differential.calibration import cross_fitted_report, softmax
from minimedassist.differential.metrics import (
    brier_score,
    expected_calibration_error,
    topk_accuracy,
)
from minimedassist.differential.model import PriorBaseline, logits_of, train_logreg, tune_C

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
AGE_BINS = [0, 18, 40, 65, np.inf]
AGE_LABELS = ["<18", "18-39", "40-64", ">=65"]


def _r(x: float) -> float:
    return round(float(x), 6)


def _metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    return {
        "top1": _r(topk_accuracy(probs, y, 1)),
        "top3": _r(topk_accuracy(probs, y, 3)),
        "top5": _r(topk_accuracy(probs, y, 5)),
        "ece": _r(expected_calibration_error(probs, y)),
        "brier": _r(brier_score(probs, y)),
    }


def _accuracy_by(groupes: pd.Series, juste: np.ndarray) -> dict:
    df = pd.DataFrame({"g": groupes.astype(str).to_numpy(), "ok": juste})
    out = df.groupby("g", observed=True)["ok"].agg(["mean", "size"])
    return {g: {"accuracy": _r(m), "n": int(n)} for g, (m, n) in out.iterrows()}


def run_m1(data_dir: Path, out_dir: Path) -> dict:
    manifeste = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    pathologies = manifeste["pathologies"]
    index = {p: i for i, p in enumerate(pathologies)}
    train = load_split("train", data_dir=data_dir)
    val = load_split("val", data_dir=data_dir)
    codes = load_frozen_evidences(data_dir / "evidences_frozen.json")
    x_tr, x_val = build_features(train, codes), build_features(val, codes)
    y_tr = np.array([index[p] for p in train["pathology"]])
    y_val = np.array([index[p] for p in val["pathology"]])

    prior = PriorBaseline().fit(y_tr, len(pathologies))
    c = tune_C(x_tr, y_tr, x_val, y_val)
    logits = logits_of(train_logreg(x_tr, y_tr, c, SEED), x_val)
    probs = softmax(logits)
    juste = probs.argmax(axis=1) == y_val

    effectifs = val["pathology"].value_counts()
    rapport = {
        "seed": SEED,
        "n_patients": manifeste["sizes"],
        "pathologies": pathologies,
        "n_evidences": len(codes),
        "mean_nonbinary_dropped_train": _r(train["n_nonbinary"].mean()),
        "C": c,
        "prior": _metrics(prior.predict_proba(len(y_val)), y_val),
        "logreg": _metrics(probs, y_val),
        "calibration": {k: _r(v) for k, v in cross_fitted_report(logits, y_val, SEED).items()},
        "accuracy_by_pathology": _accuracy_by(val["pathology"], juste),
        "accuracy_by_sex": _accuracy_by(val["sex"], juste),
        "accuracy_by_age_band": _accuracy_by(
            pd.cut(val["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False), juste
        ),
        "limites": [
            "Données synthétiques DDXPlus : ces chiffres ne sont pas une performance clinique.",
            "Le modèle reçoit d'emblée toutes les evidences binaires ; les evidences catégorielles "
            f"et à choix multiples (en moyenne {train['n_nonbinary'].mean():.1f} par patient) "
            "sont écartées.",
            "C et la température sont choisis sur la validation : ces chiffres sont légèrement "
            "optimistes. Le jeu de test n'a pas été lu.",
            f"Petits effectifs par pathologie en validation (minimum {int(effectifs.min())}) : "
            "les exactitudes par pathologie ont de larges marges d'erreur.",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m1_validation.json").write_text(
        json.dumps(rapport, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    (out_dir / "m1_validation.md").write_text(_markdown(rapport), encoding="utf-8")
    return rapport


def _markdown(r: dict) -> str:
    def ligne(nom: str, m: dict) -> str:
        return (
            f"| {nom} | {m['top1']:.3f} | {m['top3']:.3f} | {m['top5']:.3f} "
            f"| {m['ece']:.3f} | {m['brier']:.3f} |"
        )

    cal = r["calibration"]
    texte = [
        "# M1 — résultats sur la validation",
        "",
        f"Patients : train {r['n_patients']['train']}, val {r['n_patients']['val']}, "
        f"test {r['n_patients']['test']} (non lu) · pathologies : {len(r['pathologies'])} · "
        f"evidences : {r['n_evidences']} · C retenu : {r['C']}",
        "",
        "| Modèle | Top-1 | Top-3 | Top-5 | ECE | Brier |",
        "|---|---|---|---|---|---|",
        ligne("A priori des classes", r["prior"]),
        ligne("Régression logistique", r["logreg"]),
        "",
        "## Calibration par température (validation croisée à 2 plis)",
        "",
        f"ECE {cal['ece_before']:.4f} → {cal['ece_after']:.4f} · "
        f"Brier {cal['brier_before']:.4f} → {cal['brier_after']:.4f} · "
        f"température finale {cal['temperature']:.3f}",
    ]
    for titre, cle in (
        ("Exactitude top-1 par pathologie", "accuracy_by_pathology"),
        ("Par sexe", "accuracy_by_sex"),
        ("Par tranche d'âge", "accuracy_by_age_band"),
    ):
        texte += ["", f"## {titre}", "", "| Groupe | Exactitude | n |", "|---|---|---|"]
        texte += [f"| {g} | {v['accuracy']:.3f} | {v['n']} |" for g, v in r[cle].items()]
    texte += ["", "## Limites", ""] + [f"- {x}" for x in r["limites"]]
    return "\n".join(texte) + "\n"


def main() -> None:
    run_m1(DEFAULT_DATA_DIR, REPORTS_DIR)
    print((REPORTS_DIR / "m1_validation.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
