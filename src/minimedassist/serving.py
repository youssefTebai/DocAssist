"""Chargement du pipeline déployé (extracteur choisi sur la validation, différentiel, sources)."""

import json
from pathlib import Path

import joblib

from minimedassist.data.catalog import load_conditions, load_evidences
from minimedassist.pipeline import MedAssistPipeline
from minimedassist.sources.corpus import charger_corpus
from minimedassist.sources.retrieval import BM25

RACINE = Path(__file__).resolve().parents[2]


def charger_extracteur(nom: str, codes: list[str], graine: int = 42):
    m2 = RACINE / "models" / "m2"
    if nom == "rules":
        from minimedassist.nlp.rules import RulesExtractor

        return RulesExtractor(codes)
    if nom in ("tfidf", "w2v"):
        return joblib.load(m2 / f"{nom}_s{graine}.joblib")
    if nom == "lstm":
        from minimedassist.nlp.lstm_attention import BiLSTMAttentionExtractor

        return BiLSTMAttentionExtractor.charger(
            codes, str(m2 / f"lstm_s{graine}.npz"), str(m2 / f"lstm_s{graine}_vocab.json")
        )
    if nom == "bert":
        from minimedassist.nlp.bert import BertExtractor

        return BertExtractor(codes).load(m2 / f"bert_s{graine}.pt")
    if nom == "hybride":
        from minimedassist.nlp.hybrid import HybridExtractor

        return HybridExtractor(
            charger_extracteur("rules", codes), charger_extracteur("bert", codes, graine)
        )
    raise ValueError(f"extracteur inconnu : {nom}")


def charger_pipeline(racine: Path = RACINE) -> MedAssistPipeline:
    artefact = racine / "models" / "m3" / "pipeline.joblib"
    if not artefact.exists():
        raise FileNotFoundError(
            "pipeline non entraîné : lancer eval/m2_extraction.py puis eval/m3_pipeline.py"
        )
    cfg = joblib.load(artefact)
    brut = racine / "data" / "raw" / "ddxplus"
    catalogue_complet = load_evidences(brut / "release_evidences.json")
    conditions = load_conditions(brut / "release_conditions.json")
    index = json.loads((racine / "data" / "raw" / "wikipedia" / "index.json").read_text("utf-8"))
    return MedAssistPipeline(
        extracteur=charger_extracteur(cfg["extracteur"], cfg["codes"]),
        codes=cfg["codes"],
        catalogue={c: catalogue_complet[c] for c in cfg["codes"]},
        classes=cfg["classes"],
        modele=cfg["modele"],
        temperature=cfg["temperature"],
        seuil=cfg["seuil"],
        moteur=BM25(charger_corpus(racine / "data" / "raw" / "wikipedia")),
        pages={i["pathologie"]: i["slug"] for i in index},
        noms_fr={c.name: c.name_fr or c.name for c in conditions.values()},
    )
