import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from minimedassist import llm
from minimedassist.schemas import DifferentialItem, ExtractedEvidence, MedAssistOutput, SourceRef


def _sortie(**changements):
    base = dict(
        drapeaux_rouges=[],
        evidences_extraites=[
            ExtractedEvidence(code="E_201", libelle="Avez-vous de la toux?", etat="presente"),
            ExtractedEvidence(code="E_91", libelle="Avez-vous de la fièvre?", etat="niee"),
        ],
        differentiel=[
            DifferentialItem(
                pathologie="Bronchite", probabilite=0.8,
                arguments_pour=["Signe présent (toux) — « La toux est le signe principal. »"],
                sources=[SourceRef(id="bronchite#0", titre="Bronchite", version="7")],
            ),
            DifferentialItem(pathologie="Pneumonie", probabilite=0.15),
        ],
        questions_utiles=[], confiance_globale=0.8, abstention=False, informations_manquantes=[],
    )  # fmt: skip
    return MedAssistOutput(**{**base, **changements})


BON_TEXTE = "La Bronchite (80 %) est proposée en premier car la toux est présente. Pas de fièvre."


@pytest.fixture
def faux_ollama(monkeypatch):
    recu, reponse = [], {"statut": 200, "corps": {"message": {"content": BON_TEXTE}}}

    class Serveur(BaseHTTPRequestHandler):
        def do_POST(self):
            recu.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(reponse["statut"])
            self.end_headers()
            self.wfile.write(json.dumps(reponse["corps"]).encode())

        def log_message(self, *args):
            pass

    serveur = HTTPServer(("127.0.0.1", 0), Serveur)
    threading.Thread(target=serveur.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "URL", f"http://127.0.0.1:{serveur.server_port}")
    yield recu, reponse
    serveur.shutdown()
    serveur.server_close()


def test_explication_acceptee_et_appel_deterministe(faux_ollama):
    recu, _ = faux_ollama
    assert llm.expliquer(_sortie()) == BON_TEXTE
    assert recu[0]["stream"] is False and recu[0]["think"] is False
    assert recu[0]["options"]["temperature"] == 0


def test_l_invite_contient_les_faits_et_pas_les_drapeaux():
    faits = llm.faits(_sortie())
    assert "Bronchite" in faits and "80 %" in faits and "toux" in faits


def test_l_invite_ne_contient_pas_les_citations_des_sources():
    # Une citation contient d'autres signes et nombres : elle ouvrirait la porte à leur ajout.
    assert "signe principal" not in llm.faits(_sortie())


def test_brouillon_de_reflexion_refuse(faux_ollama):
    # qwen3:4b écrivait son raisonnement (« Hmm, l'utilisateur demande… ») dans la réponse.
    _, reponse = faux_ollama
    reponse["corps"] = {"message": {"content": "L'utilisateur demande la Bronchite (80 %), toux."}}
    with pytest.raises(llm.ExplicationRefusee, match="raisonnement"):
        llm.expliquer(_sortie())


def test_reponse_coupee_refusee(faux_ollama):
    _, reponse = faux_ollama
    reponse["corps"] = {"message": {"content": BON_TEXTE}, "done_reason": "length"}
    with pytest.raises(llm.OllamaIndisponible, match="coupé"):
        llm.expliquer(_sortie())


@pytest.mark.parametrize("texte, motif", [
    ("La Bronchite (80 %) est probable, avec une dyspnée.", "signe"),
    ("La Bronchite (95 %) est proposée car la toux est présente.", "nombre"),
    ("La Bronchite (80 %) est proposée, avec toux et fièvre.", "signe"),
    ("La Bronchite (80 %) est proposée ; donner un antibiotique.", "traitement"),
    ("La toux évoque la première hypothèse.", "hypothèse"),
    ("La Bronchite (80 %) est proposée ; penser à une Embolie pulmonaire.", "maladie"),
    ("", "vide"),
])  # fmt: skip
def test_explication_qui_ajoute_quelque_chose_est_refusee(faux_ollama, texte, motif):
    _, reponse = faux_ollama
    reponse["corps"] = {"message": {"content": texte}}
    with pytest.raises(llm.ExplicationRefusee, match=motif):
        llm.expliquer(_sortie(), autres_pathologies=["Embolie pulmonaire", "Bronchite"])


def test_aucun_appel_en_cas_d_abstention(faux_ollama):
    recu, _ = faux_ollama
    sortie = _sortie(differentiel=[], abstention=True, informations_manquantes=["examen"])
    with pytest.raises(ValueError, match="abstention"):
        llm.expliquer(sortie)
    assert recu == []


def test_modele_absent_donne_la_commande(faux_ollama):
    _, reponse = faux_ollama
    reponse.update(statut=404, corps={"error": "model not found"})
    with pytest.raises(llm.OllamaIndisponible, match="ollama pull"):
        llm.expliquer(_sortie())


def test_ollama_arrete_donne_un_message_clair(monkeypatch):
    monkeypatch.setattr(llm, "URL", "http://127.0.0.1:9")
    with pytest.raises(llm.OllamaIndisponible, match="Ollama ne répond pas"):
        llm.expliquer(_sortie())


@pytest.mark.parametrize("texte", [
    "L'obstruction artérielle ou surcharge pulmonaire (100 %) est proposée, toux présente.",
    "OAP/Surcharge pulmonaire est l'hypothèse proposée, car la toux est présente.",
])  # fmt: skip
def test_nom_exact_et_pourcentage_de_la_premiere_hypothese_exiges(texte):
    # Cas réel : « OAP » (œdème aigu du poumon) devenait « obstruction artérielle pulmonaire ».
    sortie = _sortie(
        differentiel=[DifferentialItem(pathologie="OAP/Surcharge pulmonaire", probabilite=1.0)]
    )
    with pytest.raises(llm.ExplicationRefusee, match="hypothèse"):
        llm.controler(texte, sortie)
    llm.controler("OAP/Surcharge pulmonaire (100 %) : toux présente, pas de fièvre.", sortie)


def test_texte_qui_se_contredit_est_refuse():
    # Cas réel (récit M05) : « rapporte un rhume […]. Pas de rhume […] » était accepté.
    with pytest.raises(llm.ExplicationRefusee, match="signe"):
        llm.controler("Bronchite (80 %) est proposée. Toux présente. Pas de toux.", _sortie())


def test_mal_de_gorge_peut_se_dire_douleur():
    gorge = ExtractedEvidence(code="E_97", libelle="Avez-vous mal à la gorge?", etat="presente")
    sortie = _sortie(evidences_extraites=[gorge])
    llm.controler("Bronchite (80 %) est proposée, avec une douleur à la gorge.", sortie)


def test_l_absence_de_signe_nie_est_dite_au_llm():
    toux = ExtractedEvidence(code="E_201", libelle="Avez-vous de la toux?", etat="presente")
    assert "Signes absents : aucun" in llm.faits(_sortie(evidences_extraites=[toux]))


def test_la_forme_demandee_suit_les_faits():
    # Avec une forme fixe, le modèle inventait « puis aucune autre hypothèse (0 %) » (récit M13).
    assert "puis [B]" in llm.consigne(_sortie()) and "Pas de [" in llm.consigne(_sortie())
    toux = ExtractedEvidence(code="E_201", libelle="Avez-vous de la toux?", etat="presente")
    seule = _sortie(
        evidences_extraites=[toux],
        differentiel=[DifferentialItem(pathologie="Bronchite", probabilite=0.995)],
    )
    assert "puis [B]" not in llm.consigne(seule) and "Pas de [" not in llm.consigne(seule)


@pytest.mark.parametrize("texte", [
    "Bronchite (80 %) est proposée. Avez-vous de la toux? non. Pas de fièvre.",
    "Bronchite (80 %) est proposée. Le récit rapporte toux : non. Pas de fièvre.",
])  # fmt: skip
def test_question_recopiee_avec_sa_reponse_est_refusee(texte):
    # Cas réels (M23, M28) : « perdu conscience? non » pour un signe présent était accepté.
    with pytest.raises(llm.ExplicationRefusee, match="question"):
        llm.controler(texte, _sortie())


@pytest.mark.parametrize("texte, oublie", [
    ("Bronchite (80 %) est proposée. Pas de fièvre.", "toux"),
    ("Bronchite (80 %) est proposée. Le récit rapporte une toux.", "fièvre"),
])  # fmt: skip
def test_signe_oublie_est_refuse(texte, oublie):
    with pytest.raises(llm.ExplicationRefusee, match=f"oublié.*{oublie}"):
        llm.controler(texte, _sortie())


def test_signe_portant_le_nom_d_une_hypothese_est_controle():
    asthme = ExtractedEvidence(code="E_124", libelle="Souffrez-vous d'asthme?", etat="presente")
    sortie = _sortie(
        evidences_extraites=[asthme],
        differentiel=[DifferentialItem(pathologie="Asthme exacerbé", probabilite=0.9)],
    )
    llm.controler("Asthme exacerbé (90 %) est proposé. Le récit rapporte un asthme.", sortie)
    with pytest.raises(llm.ExplicationRefusee, match="signe"):
        llm.controler("Asthme exacerbé (90 %) est proposé. Pas d'asthme.", sortie)


def test_pourcentages_echanges_entre_hypotheses_refuses():
    texte = "Bronchite (15 %), puis Pneumonie (80 %). Le récit rapporte une toux. Pas de fièvre."
    with pytest.raises(llm.ExplicationRefusee, match="hypothèse"):
        llm.controler(texte, _sortie())


def test_les_signes_sont_donnes_en_affirmations():
    assert "?" not in llm.faits(_sortie())


@pytest.mark.parametrize("code", sorted(llm.MOTS_CLES))
def test_chaque_signe_a_une_formulation_reconnue_par_le_controle(code):
    signe = llm.formulation(code)
    assert code in llm._codes(f"Le récit rapporte {signe}.", 1)
    assert code in llm._codes(f"Pas de {signe}.", 2)
    assert code not in llm._codes(f"Pas de {signe}.", 1)  # sinon fausse alerte (24/28)


def test_une_seule_negation_demandee_pour_un_seul_signe_absent():
    # Avec deux « pas de » dans la forme, le modèle écrivait « Pas de fièvre, pas de fièvre ».
    assert llm.consigne(_sortie()).lower().count("pas de [") == 1


def test_contradiction_dans_la_meme_phrase_est_refusee():
    texte = "Bronchite (80 %) est proposée : une toux, pas de fièvre, pas de toux."
    with pytest.raises(llm.ExplicationRefusee, match="signe"):
        llm.controler(texte, _sortie())


def test_antecedent_du_meme_nom_qu_une_hypothese_non_citee():
    # Cas réel (M24) : « Pneumonie » à moins de 1 % n'est pas citée, l'antécédent l'est.
    antecedent = ExtractedEvidence(code="E_118", libelle="Pneumonie passée?", etat="presente")
    sortie = _sortie(
        evidences_extraites=[antecedent],
        differentiel=[
            DifferentialItem(pathologie="Bronchite", probabilite=0.99),
            DifferentialItem(pathologie="Pneumonie", probabilite=0.004),
        ],
    )
    assert "antécédent de pneumonie" in llm.faits(sortie)
    llm.controler("Bronchite (99 %). Le récit rapporte un antécédent de pneumonie.", sortie)
