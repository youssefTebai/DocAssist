from streamlit.testing.v1 import AppTest

from minimedassist import llm, serving
from minimedassist.schemas import DifferentialItem, MedAssistOutput


class _PipelineInterdit:
    def analyser(self, *args):
        raise AssertionError("aucune analyse ne doit partir sans récit")


def test_recit_vide_bouton_actif_et_message_clair(monkeypatch):
    # Un bouton grisé restait bloqué tant que la zone de texte gardait le curseur.
    monkeypatch.setattr(serving, "charger_pipeline", lambda: _PipelineInterdit())
    app = AppTest.from_file(str(serving.RACINE / "app.py"), default_timeout=30).run()
    bouton = next(b for b in app.button if b.label == "Analyser")
    assert not bouton.disabled
    bouton.click().run()
    assert not app.exception
    assert any("récit" in w.value for w in app.warning)


def test_age_et_sexe_doivent_etre_saisis(monkeypatch):
    # L'âge restait à 40 ans par défaut, même pour un récit d'enfant : le modèle l'utilisait.
    monkeypatch.setattr(serving, "charger_pipeline", lambda: _PipelineInterdit())
    app = AppTest.from_file(str(serving.RACINE / "app.py"), default_timeout=30).run()
    app.text_area[0].input("Enfant de 3 ans, toux rauque.")
    next(b for b in app.button if b.label == "Analyser").click().run()
    assert not app.exception
    assert any("âge" in w.value and "sexe" in w.value for w in app.warning)


def test_hors_domaine_n_affiche_pas_de_confiance(monkeypatch):
    sortie = MedAssistOutput(
        drapeaux_rouges=[], evidences_extraites=[], differentiel=[], questions_utiles=[],
        confiance_globale=0.95, abstention=True, motif_abstention="hors_domaine",
        informations_manquantes=["Aucun signe respiratoire ou ORL"],
    )  # fmt: skip
    app = AppTest.from_file(str(serving.RACINE / "app.py"), default_timeout=30)
    monkeypatch.setattr(serving, "charger_pipeline", lambda: _PipelineInterdit())
    app.session_state["sortie"] = sortie
    app.session_state["texte"] = "x"
    app.run()
    assert not app.exception
    assert len(app.metric) == 0
    assert any("Hors du domaine" in w.value for w in app.warning)


def _app_avec_differentiel(monkeypatch, expliquer):
    monkeypatch.setattr(serving, "charger_pipeline", lambda: _PipelineInterdit())
    monkeypatch.setattr(llm, "expliquer", expliquer)
    app = AppTest.from_file(str(serving.RACINE / "app.py"), default_timeout=30)
    app.session_state["sortie"] = MedAssistOutput(
        drapeaux_rouges=[], evidences_extraites=[], questions_utiles=[], confiance_globale=0.8,
        differentiel=[DifferentialItem(pathologie="Bronchite", probabilite=0.8)],
        abstention=False, informations_manquantes=[],
    )  # fmt: skip
    app.session_state["texte"] = "x"
    app.run()
    next(b for b in app.button if "LLM" in b.label).click().run()
    assert not app.exception
    return app


def test_explication_llm_affichee_et_signalee_comme_generee(monkeypatch):
    app = _app_avec_differentiel(monkeypatch, lambda *a, **k: "Texte généré.")
    assert any("Texte généré." in i.value for i in app.info)
    assert any("généré par un LLM" in c.value for c in app.caption)


def test_ollama_indisponible_laisse_le_diagnostic_affiche(monkeypatch):
    def panne(*a, **k):
        raise llm.OllamaIndisponible("Ollama ne répond pas")

    app = _app_avec_differentiel(monkeypatch, panne)
    assert any("Ollama ne répond pas" in w.value for w in app.warning)
    assert len(app.metric) == 1
