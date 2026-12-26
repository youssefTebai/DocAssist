import json

import pytest

from minimedassist.sources.corpus import Passage, charger_corpus, decouper_passages
from minimedassist.sources.retrieval import BM25, verifier_citation

TEXTE = (
    "La pneumonie est une infection du poumon.\n\n"
    "== Symptômes ==\n"
    "Les symptômes comprennent la fièvre, la toux productive et une douleur thoracique. "
    "Les frissons sont fréquents.\n\n"
    "== Traitement ==\n"
    "Le traitement repose sur les antibiotiques lorsque la cause est bactérienne."
)


def test_decoupage_en_passages_avec_section_et_ids_stables():
    ps = decouper_passages("pneumonie", "Pneumonie", "99", "https://x/y", TEXTE, max_mots=40)
    assert [p.section for p in ps][:2] == ["Introduction", "Symptômes"]
    assert ps[0].id == "pneumonie#0" and len({p.id for p in ps}) == len(ps)
    assert all(p.version == "99" and p.titre == "Pneumonie" for p in ps)
    assert all(len(p.texte.split()) <= 60 for p in ps)


def test_passage_trop_long_est_coupe():
    long_texte = "Mot " * 400
    ps = decouper_passages("a", "A", "1", "u", long_texte, max_mots=100)
    assert len(ps) >= 4


def test_bm25_trouve_le_passage_pertinent():
    ps = decouper_passages("pneumonie", "Pneumonie", "99", "u", TEXTE, max_mots=40)
    moteur = BM25(ps)
    haut = moteur.rechercher("toux productive fièvre douleur thoracique", k=1)[0]
    assert haut[0].section == "Symptômes" and haut[1] > 0


def test_bm25_requete_sans_mot_connu_donne_rien():
    moteur = BM25(decouper_passages("p", "P", "1", "u", TEXTE))
    assert moteur.rechercher("zzzz qqqq", k=3) == []


def test_verificateur_de_citation_exige_le_texte_verbatim():
    p = Passage("p#0", "P", "1", "u", "Intro", "La fièvre et la toux sont fréquentes.")
    assert verifier_citation(p, "la fièvre et la toux")  # casse ignorée
    assert not verifier_citation(p, "la fièvre et les frissons")
    assert not verifier_citation(p, "")


def test_charger_corpus_refuse_un_dossier_vide(tmp_path):
    with pytest.raises(FileNotFoundError, match="corpus"):
        charger_corpus(tmp_path)


def test_charger_corpus_lit_un_index(tmp_path):
    (tmp_path / "pneumonie.json").write_text(
        json.dumps({"slug": "pneumonie", "titre": "Pneumonie", "revid": "99",
                    "url": "https://x/y", "texte": TEXTE}), encoding="utf-8")  # fmt: skip
    assert len(charger_corpus(tmp_path)) >= 2
