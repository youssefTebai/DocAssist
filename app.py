"""Mini-MedAssist — interface Streamlit (aide à la décision pour médecins).

    .venv\\Scripts\\streamlit run app.py
"""

import json
from pathlib import Path

import streamlit as st

from minimedassist import llm
from minimedassist.audit import journaliser
from minimedassist.serving import charger_pipeline

RACINE = Path(__file__).resolve().parent
AUDIT = RACINE / "logs" / "audit.jsonl"
EXEMPLES = RACINE / "data" / "manual" / "narratives_manuelles.json"

st.set_page_config(page_title="Mini-MedAssist", page_icon="🩺", layout="wide")
st.error(
    "**Aide à la décision — ne remplace pas le jugement médical.** "
    "Outil de cours, données synthétiques : ne pas utiliser sur de vrais patients."
)
st.title("Mini-MedAssist — pneumologie et ORL")


@st.cache_resource(show_spinner="Chargement des modèles…")
def pipeline():
    return charger_pipeline()


try:
    pipe = pipeline()
except FileNotFoundError as e:
    st.warning(str(e))
    st.stop()

exemples = json.loads(EXEMPLES.read_text(encoding="utf-8"))["recits"] if EXEMPLES.exists() else []
col_g, col_d = st.columns([1, 1])
with col_g:
    choix = st.selectbox("Exemple (récit rédigé à la main)", ["—"] + [e["id"] for e in exemples])
    defaut = next((e["texte"] for e in exemples if e["id"] == choix), "")
    texte = st.text_area("Récit clinique (français)", value=defaut, height=220)
    c1, c2 = st.columns(2)
    age = c1.number_input("Âge", 0, 110, value=None, placeholder="à saisir")
    sexe = c2.selectbox("Sexe", ["F", "M"], index=None, placeholder="à choisir")
    lancer = st.button("Analyser", type="primary")

if lancer and not texte.strip():
    st.session_state.pop("sortie", None)
    st.warning("Saisissez un récit clinique ou choisissez un exemple avant d'analyser.")
elif lancer and (age is None or sexe is None):
    st.session_state.pop("sortie", None)
    st.warning("Indiquez l'âge et le sexe du patient : le modèle les utilise.")
elif lancer:
    st.session_state["sortie"] = pipe.analyser(texte, int(age), sexe)
    st.session_state["texte"] = texte
    st.session_state.pop("explication", None)

sortie = st.session_state.get("sortie")
if sortie:
    with col_d:
        if sortie.drapeaux_rouges:
            for f in sortie.drapeaux_rouges:
                st.error(f"🚩 **{f.signe}**\n\nConduite : {f.action}  \n_Règle {f.regle}_")
        else:
            st.success("Aucun drapeau rouge détecté par les règles (cela n'exclut rien).")
        if sortie.motif_abstention == "hors_domaine":
            # Pas de pourcentage : hors du domaine, la confiance du modèle n'a aucun sens.
            st.warning("**Hors du domaine — le système s'abstient.**")
            for q in sortie.informations_manquantes:
                st.write(q)
        elif sortie.abstention:
            st.metric("Confiance globale (calibrée)", f"{sortie.confiance_globale:.0%}")
            st.warning("**Preuves insuffisantes — le système s'abstient.** Informations utiles :")
            for q in sortie.informations_manquantes:
                st.write(f"- {q}")
        else:
            st.metric("Confiance globale (calibrée)", f"{sortie.confiance_globale:.0%}")
            st.subheader("Différentiel (top 5)")
            for it in sortie.differentiel:
                st.progress(it.probabilite, text=f"{it.pathologie} — {it.probabilite:.0%}")
                if it.arguments_pour or it.arguments_contre:
                    with st.expander("Arguments et sources"):
                        for a in it.arguments_pour:
                            st.write("✅ " + a)
                        for a in it.arguments_contre:
                            st.write("⚠️ " + a)
                        for s in it.sources:
                            st.caption(f"Source : {s.titre} (passage {s.id}, révision {s.version})")
                else:
                    st.caption("Aucune source n'étaie ce diagnostic : preuves insuffisantes.")
            if sortie.questions_utiles:
                st.subheader("Questions qui départageraient le mieux")
                for q in sortie.questions_utiles:
                    st.write(f"- {q}")
            if st.button("Rédiger une explication (LLM local, optionnel)"):
                autres = list(getattr(pipe, "noms_fr", {}).values())
                try:
                    with st.spinner("Rédaction par le LLM local (peut prendre une minute)…"):
                        st.session_state["explication"] = llm.expliquer(sortie, autres)
                except llm.OllamaIndisponible as e:
                    st.session_state.pop("explication", None)
                    st.warning(str(e))
                except llm.ExplicationRefusee as e:
                    st.session_state.pop("explication", None)
                    st.warning(f"Texte du LLM refusé par le contrôle, non affiché : {e}.")
            if st.session_state.get("explication"):
                st.info(st.session_state["explication"])
                st.caption(
                    f"Texte généré par un LLM ({llm.MODELE}) à partir du résultat ci-dessus : "
                    "il peut contenir des erreurs et ne change ni le différentiel ni les alertes."
                )
        with st.expander("Evidences extraites du récit"):
            for e in sortie.evidences_extraites:
                st.write(("✔️ présente : " if e.etat == "presente" else "✖️ niée : ") + e.libelle)
        st.caption(sortie.avertissement)
        d1, d2 = st.columns(2)
        for bouton, decision in ((d1, "validee"), (d2, "rejetee")):
            if bouton.button("Valider" if decision == "validee" else "Rejeter"):
                journaliser(sortie, st.session_state["texte"], AUDIT, decision=decision)
                st.toast(f"Décision enregistrée dans {AUDIT.name} (sans le texte du patient).")
