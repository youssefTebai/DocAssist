import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from minimedassist.audit import journaliser
from minimedassist.data.catalog import Evidence
from minimedassist.pipeline import MedAssistPipeline, _phrase_support
from minimedassist.sources.corpus import Passage
from minimedassist.sources.retrieval import BM25

CODES = ["E_201", "E_91", "E_97"]
CATALOGUE = {
    "E_201": Evidence("E_201", "Avez-vous de la toux?", "cough", False, True),
    "E_91": Evidence("E_91", "Avez-vous de la fièvre?", "fever", False, True),
    "E_97": Evidence("E_97", "Avez-vous mal à la gorge?", "sore throat", False, True),
}
CLASSES = ["Pneumonia", "URTI", "Influenza"]
PASSAGES = [
    Passage("pneumonie#0", "Pneumonie", "99", "u", "Symptômes",
            "La pneumonie provoque de la fièvre et une toux productive. Le patient peut être fatigué."),
    Passage("rhume#0", "Rhume", "7", "u", "Symptômes", "Le rhume provoque un mal de gorge et un nez bouché."),
    Passage("grippe#0", "Grippe", "5", "u", "Symptômes", "La grippe provoque une forte fièvre et des courbatures."),
]  # fmt: skip
PAGES = {"Pneumonia": "pneumonie", "URTI": "rhume", "Influenza": "grippe"}
NOMS_FR = {"Pneumonia": "Pneumonie", "URTI": "Rhinopharyngite", "Influenza": "Grippe"}


class Faux:
    def __init__(self, etats):
        self.etats = np.array([etats], dtype=np.int8)

    def predict(self, textes):
        return self.etats


def _pipeline(etats, seuil=0.5):
    x = np.array(
        [[1, 1, 0, 0.4, 0], [1, 0, 0, 0.4, 0], [0, 0, 1, 0.3, 1], [0, 0, 1, 0.2, 0],
         [0, 1, 0, 0.3, 1], [0, 1, 0, 0.2, 0]] * 10, dtype=float,
    )  # fmt: skip
    y = np.array([0, 0, 1, 1, 2, 2] * 10)
    lr = LogisticRegression(max_iter=500).fit(x, y)
    return MedAssistPipeline(
        extracteur=Faux(etats), codes=CODES, catalogue=CATALOGUE, classes=CLASSES, modele=lr,
        temperature=1.0, seuil=seuil, moteur=BM25(PASSAGES), pages=PAGES, noms_fr=NOMS_FR,
    )  # fmt: skip


def test_sortie_valide_avec_sources_et_questions():
    sortie = _pipeline([1, 1, 0]).analyser("toux et fièvre", age=40, sexe="M")
    assert not sortie.abstention
    top = sortie.differentiel[0]
    assert top.pathologie == "Pneumonie" and top.sources and top.sources[0].version == "99"
    assert any("fièvre" in a.lower() or "toux" in a.lower() for a in top.arguments_pour)
    assert [e.etat for e in sortie.evidences_extraites] == ["presente", "presente"]
    assert sortie.questions_utiles  # E_97 n'est pas mentionnée


def test_abstention_quand_la_confiance_est_sous_le_seuil():
    sortie = _pipeline([0, 0, 0], seuil=0.99).analyser("rien", age=40, sexe="F")
    assert sortie.abstention and sortie.differentiel == [] and sortie.informations_manquantes


def test_argument_toujours_cite_une_source_verbatim():
    sortie = _pipeline([1, 1, 0]).analyser("toux et fièvre", age=40, sexe="M")
    for item in sortie.differentiel:
        for arg in item.arguments_pour:
            assert any(arg.split("« ")[-1].rstrip(" »") in p.texte for p in PASSAGES)


def test_drapeau_rouge_independant_du_modele():
    sortie = _pipeline([0, 0, 0], seuil=0.99).analyser("Elle crache du sang depuis ce matin.", 40, "F")
    assert any(f.regle == "RF02_HEMOPTYSIE" for f in sortie.drapeaux_rouges)


def test_journal_d_audit_sans_texte_en_clair(tmp_path):
    sortie = _pipeline([1, 1, 0]).analyser("toux et fièvre", age=40, sexe="M")
    chemin = tmp_path / "audit.jsonl"
    journaliser(sortie, "toux et fièvre", chemin, decision="validee")
    ligne = json.loads(chemin.read_text(encoding="utf-8").strip())
    assert "toux et fièvre" not in chemin.read_text(encoding="utf-8")
    assert ligne["decision_medecin"] == "validee" and len(ligne["texte_sha256"]) == 64
    with pytest.raises(ValueError, match="décision"):
        journaliser(sortie, "x", chemin, decision="peut-être")


def test_recherche_restreinte_a_une_page():
    moteur = BM25(PASSAGES)
    r = moteur.rechercher("fièvre toux", k=3, prefixe="grippe#")
    assert r and all(p.id.startswith("grippe#") for p, _ in r)


def test_recit_hors_domaine_abstention_meme_avec_une_forte_confiance():
    # Cas réel : « douleurs urinaires » donnait une otite à 95 %.
    sortie = _pipeline([1, 1, 0], seuil=0.0).analyser("Douleurs urinaires, boit peu d'eau.", 26, "F")
    assert sortie.abstention and sortie.motif_abstention == "hors_domaine"
    assert sortie.differentiel == [] and sortie.questions_utiles == []
    assert "pneumologie" in sortie.informations_manquantes[0]


def test_motif_d_abstention_absent_ou_confiance_faible():
    assert _pipeline([1, 1, 0]).analyser("toux et fièvre", 40, "M").motif_abstention is None
    faible = _pipeline([1, 1, 0], seuil=1.0).analyser("toux et fièvre", 40, "M")
    assert faible.motif_abstention == "confiance_faible"


def test_phrase_qui_dit_le_signe_rare_ou_absent_n_est_pas_un_argument():
    assert _phrase_support("La douleur est rare.", "douleur") is None
    assert _phrase_support("Il n'y a pas de douleur. La douleur est vive.", "douleur") == "La douleur est vive."
