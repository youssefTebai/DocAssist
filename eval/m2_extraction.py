"""M2 — extraction d'evidences : entraîne un modèle (train), prédit val / val(variantes vues) /
30 récits manuels, puis agrège un rapport. Ne lit JAMAIS le test.

    python eval/m2_extraction.py train <rules|tfidf|w2v|lstm|bert> [--seed N]
    python eval/m2_extraction.py report
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from minimedassist.data.features import load_frozen_evidences  # noqa: E402
from minimedassist.nlp.dataset import build_split  # noqa: E402
from minimedassist.nlp.metrics import extraction_report, paired_bootstrap  # noqa: E402
from minimedassist.nlp.rules import RulesExtractor  # noqa: E402

DATA = RACINE / "data" / "processed"
MANUEL = RACINE / "data" / "manual" / "narratives_manuelles.json"
SORTIE = RACINE / "eval" / "reports" / "m2"
MODELES_DIR = RACINE / "models" / "m2"
ORDRE = ["rules", "tfidf", "w2v", "lstm", "bert", "hybride"]
NOMS = {"rules": "Règles (repère 0)", "tfidf": "TF-IDF + LogReg", "w2v": "Word2Vec moyen + LogReg",
        "lstm": "BiLSTM + attention", "bert": "DistilBERT multilingue", "hybride": "Hybride règles + DistilBERT"}  # fmt: skip


def codes_et_types():
    codes = load_frozen_evidences(DATA / "evidences_frozen.json")
    brut = json.loads((DATA / "evidences_frozen.json").read_text(encoding="utf-8"))
    types = {b["code"]: "antecedent" if b["is_antecedent"] else "symptome" for b in brut}
    return codes, types


def charger_manuel(codes):
    brut = json.loads(MANUEL.read_text(encoding="utf-8"))["recits"]
    etats = np.zeros((len(brut), len(codes)), dtype=np.int8)
    for i, r in enumerate(brut):
        for c in r["presentes"]:
            etats[i, codes.index(c)] = 1
        for c in r["niees"]:
            etats[i, codes.index(c)] = 2
    return [r["texte"] for r in brut], etats


def jeux(codes):
    return {
        "train": build_split("train", codes),
        "val": build_split("val", codes),
        "val_vus": build_split("val", codes, mode="train"),
    }


def entrainer(nom: str, seed: int, codes, train, val):
    if nom == "rules":
        return RulesExtractor(codes)
    if nom == "tfidf":
        from minimedassist.nlp.learned import TfidfExtractor

        return TfidfExtractor(codes, C=10.0, seed=seed).fit(train.textes, train.etats)
    if nom == "w2v":
        from minimedassist.nlp.embeddings import Word2VecExtractor

        return Word2VecExtractor(codes, dim=100, C=10.0, seed=seed).fit(train.textes, train.etats)
    if nom == "lstm":
        from minimedassist.nlp.lstm_attention import BiLSTMAttentionExtractor

        m = BiLSTMAttentionExtractor(codes, seed=seed)
        return m.fit(train.textes, train.etats, val.textes, val.etats)
    if nom == "bert":
        from minimedassist.nlp.bert import BertExtractor

        m = BertExtractor(codes, seed=seed)
        return m.fit(train.textes, train.etats, val.textes, val.etats)
    raise ValueError(f"modèle inconnu : {nom}")


def sauvegarder(nom, seed, modele):
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    base = MODELES_DIR / f"{nom}_s{seed}"
    if nom in ("tfidf", "w2v"):
        import joblib

        joblib.dump(modele, f"{base}.joblib")
    elif nom == "lstm":
        modele.sauver(f"{base}.npz", str(MODELES_DIR / f"{nom}_s{seed}_vocab.json"))
    elif nom == "bert":
        modele.save(f"{base}.pt")


def cmd_train(nom: str, seed: int) -> None:
    codes, _ = codes_et_types()
    d = jeux(codes)
    t0 = time.time()
    modele = entrainer(nom, seed, codes, d["train"], d["val"])
    duree_fit = time.time() - t0
    textes_m, etats_m = charger_manuel(codes)
    t1 = time.time()
    p_val = modele.predict(d["val"].textes)
    duree_pred = time.time() - t1
    sortie = {
        "val": p_val,
        "val_vus": modele.predict(d["val_vus"].textes),
        "manuel": modele.predict(textes_m),
    }
    SORTIE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SORTIE / f"preds_{nom}_s{seed}.npz", **sortie)
    meta = {"modele": nom, "seed": seed, "secondes_entrainement": round(duree_fit, 1),
            "secondes_prediction_val": round(duree_pred, 2)}  # fmt: skip
    hist = getattr(modele, "historique_", None)
    if hist is not None:
        meta["historique"] = hist if isinstance(hist, list) else {k: [float(x) for x in v] for k, v in hist.items()}
    (SORTIE / f"meta_{nom}_s{seed}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if nom != "rules":
        sauvegarder(nom, seed, modele)
    r = extraction_report(d["val"].etats, p_val, codes, {})
    print(f"{nom} seed={seed} : F1 mentions val = {r['f1_mentions']:.3f} ({duree_fit:.0f} s)")


def _moy_std(valeurs):
    return float(np.mean(valeurs)), float(np.std(valeurs))


def cmd_derive() -> None:
    """Prédictions du hybride = règles prioritaires + DistilBERT, pour chaque graine BERT."""
    from minimedassist.nlp.hybrid import combiner

    regles = np.load(SORTIE / "preds_rules_s42.npz")
    for f in sorted(SORTIE.glob("preds_bert_s*.npz")):
        bert = np.load(f)
        graine = f.stem.rsplit("_s", 1)[1]
        np.savez_compressed(SORTIE / f"preds_hybride_s{graine}.npz",
                            **{j: combiner(regles[j], bert[j]) for j in ("val", "val_vus", "manuel")})  # fmt: skip
        print(f"hybride seed={graine} dérivé")


def cmd_report() -> None:
    codes, types = codes_et_types()
    d = jeux(codes)
    _, etats_m = charger_manuel(codes)
    verites = {"val": d["val"].etats, "val_vus": d["val_vus"].etats, "manuel": etats_m}
    resultats, preds_ref = {}, {}
    for nom in ORDRE:
        fichiers = sorted(SORTIE.glob(f"preds_{nom}_s*.npz"))
        if not fichiers:
            continue
        par_jeu = {j: [] for j in verites}
        for f in fichiers:
            z = np.load(f)
            for j in verites:
                par_jeu[j].append(extraction_report(verites[j], z[j], codes, types))
        preds_ref[nom] = np.load(fichiers[0])["val"]
        res = {"seeds": len(fichiers)}
        for j, rapports in par_jeu.items():
            res[j] = {
                m: dict(zip(("moyenne", "ecart_type"), _moy_std([r[m] for r in rapports]), strict=True))
                for m in ("f1_mentions", "f1_detection", "f1_presente", "f1_niee", "exact_match_doc")
            }
        res["par_type_val"] = {t: _moy_std([r["par_type"][t]["f1_mentions"] for r in par_jeu["val"]])
                               for t in ("symptome", "antecedent")}  # fmt: skip
        res["pires_evidences_val"] = sorted(
            ((c, float(np.mean([r["par_evidence"][c] for r in par_jeu["val"]]))) for c in codes),
            key=lambda x: x[1])[:5]  # fmt: skip
        resultats[nom] = res
    meilleur = max(resultats, key=lambda n: resultats[n]["val"]["f1_mentions"]["moyenne"])
    tests = {n: paired_bootstrap(d["val"].etats, preds_ref[meilleur], preds_ref[n], n_boot=500, seed=0)
             for n in preds_ref if n != meilleur}  # fmt: skip
    # confusions du meilleur modèle (états vrais x prédits) sur val
    conf = np.zeros((3, 3), dtype=int)
    for v, p in zip(d["val"].etats.ravel(), preds_ref[meilleur].ravel(), strict=True):
        conf[v, p] += 1
    sortie = {"meilleur_sur_validation": meilleur, "resultats": resultats,
              "bootstrap_meilleur_moins_autre_val": tests, "confusion_meilleur_val": conf.tolist(),
              "etats": ["non mentionnée", "présente", "niée"],
              "tailles": {"train": len(d["train"].textes), "val": len(d["val"].textes),
                          "manuel": int(etats_m.shape[0])}}  # fmt: skip
    (RACINE / "eval" / "reports" / "m2_extraction.json").write_text(
        json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    (RACINE / "eval" / "reports" / "m2_extraction.md").write_text(rendre_md(sortie), encoding="utf-8")
    print("rapport écrit : eval/reports/m2_extraction.md")


def rendre_md(s: dict) -> str:
    f = lambda x: f"{x['moyenne']:.3f}" + (f" ± {x['ecart_type']:.3f}" if x["ecart_type"] > 0 else "")  # noqa: E731
    L = ["# M2 — extraction d'evidences (3 états par evidence)", "",
         f"Train {s['tailles']['train']} récits · validation {s['tailles']['val']} · "
         f"récits manuels {s['tailles']['manuel']} (test non lu). "
         "Métrique principale : F1 des mentions (état exact et non nul).", ""]  # fmt: skip
    for jeu, titre in (("val", "Validation générée (toutes variantes)"),
                       ("val_vus", "Validation générée (variantes vues à l'entraînement)"),
                       ("manuel", "30 récits rédigés à la main")):  # fmt: skip
        L += [f"## {titre}", "", "| Modèle | F1 mentions | F1 détection | F1 présente | F1 niée | Doc exact |",
              "|---|---|---|---|---|---|"]  # fmt: skip
        for n, r in s["resultats"].items():
            j = r[jeu]
            L.append(f"| {NOMS[n]} (n={r['seeds']}) | {f(j['f1_mentions'])} | {f(j['f1_detection'])} | "
                     f"{f(j['f1_presente'])} | {f(j['f1_niee'])} | {f(j['exact_match_doc'])} |")  # fmt: skip
        L.append("")
    L += ["## Symptômes vs antécédents (F1 mentions, validation)", "", "| Modèle | Symptômes | Antécédents |", "|---|---|---|"]
    for n, r in s["resultats"].items():
        L.append(f"| {NOMS[n]} | {r['par_type_val']['symptome'][0]:.3f} | {r['par_type_val']['antecedent'][0]:.3f} |")
    L += ["", f"## Meilleur sur la validation : {NOMS[s['meilleur_sur_validation']]}", "",
          "Bootstrap apparié (500 rééchantillonnages, validation) : F1(meilleur) − F1(autre).", "",
          "| Autre modèle | Différence | IC95 % | p |", "|---|---|---|---|"]  # fmt: skip
    for n, t in s["bootstrap_meilleur_moins_autre_val"].items():
        L.append(f"| {NOMS[n]} | {t['diff']:+.3f} | [{t['ic95'][0]:+.3f} ; {t['ic95'][1]:+.3f}] | {t['p']:.3f} |")
    L += ["", "### Confusion du meilleur modèle (lignes = vrai, colonnes = prédit)", "",
          "| vrai \\ prédit | " + " | ".join(s["etats"]) + " |", "|---|---|---|---|"]  # fmt: skip
    for i, ligne in enumerate(s["confusion_meilleur_val"]):
        L.append(f"| {s['etats'][i]} | " + " | ".join(str(x) for x in ligne) + " |")
    L += ["", "### Evidences les plus difficiles (validation, F1 des mentions)", ""]
    for n, r in s["resultats"].items():
        L.append(f"- {NOMS[n]} : " + ", ".join(f"{c} ({v:.2f})" for c, v in r["pires_evidences_val"]))
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("commande", choices=["train", "derive", "report"])
    ap.add_argument("modele", nargs="?", choices=ORDRE)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.commande == "train":
        if not a.modele:
            ap.error("indiquer le modèle à entraîner")
        cmd_train(a.modele, a.seed)
    elif a.commande == "derive":
        cmd_derive()
    else:
        cmd_report()


if __name__ == "__main__":
    main()
