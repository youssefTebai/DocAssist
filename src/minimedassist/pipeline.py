"""Assemblage : texte libre -> drapeaux rouges, evidences, différentiel calibré, sources citées,
abstention et questions utiles. Toute justification cite un passage ; sinon aucune justification."""

import re

import numpy as np

from minimedassist.abstention import questions_discriminantes
from minimedassist.differential.calibration import apply_temperature
from minimedassist.differential.model import logits_of
from minimedassist.domaine import signes_du_domaine
from minimedassist.redflags import detecter
from minimedassist.schemas import (
    DifferentialItem,
    ExtractedEvidence,
    MedAssistOutput,
    SourceRef,
)
from minimedassist.sources.queries import TERMES
from minimedassist.sources.retrieval import BM25, tokens

MAX_ARGUMENTS = 3
MESSAGE_HORS_DOMAINE = (
    "Aucun signe respiratoire ou ORL reconnu dans le récit : l'outil ne couvre que 15 pathologies "
    "de pneumologie et d'ORL. Préciser un signe de ce domaine, ou ne pas utiliser l'outil."
)
# « La douleur est rare » contient le mot cherché mais n'étaie pas le signe : phrase écartée.
_SIGNE_RARE_OU_ABSENT = re.compile(
    r"\b(?:rares?|rarement|absen\w+|exceptionnel\w*|inhabituel\w*|sans|aucune?|pas|ni)\b", re.I
)


def _phrases(texte: str) -> list[str]:
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", texte) if p.strip()]


def _phrase_support(passage_texte: str, terme: str) -> str | None:
    """Première phrase contenant un mot du terme (mot entier) sans le dire rare ou absent."""
    voulus = set(tokens(terme))
    for phrase in _phrases(passage_texte):
        if voulus & set(tokens(phrase)) and not _SIGNE_RARE_OU_ABSENT.search(phrase):
            return phrase
    return None


class MedAssistPipeline:
    def __init__(self, *, extracteur, codes, catalogue, classes, modele, temperature, seuil,
                 moteur: BM25, pages: dict[str, str], noms_fr: dict[str, str]):  # fmt: skip
        self.extracteur, self.codes, self.catalogue = extracteur, list(codes), catalogue
        self.classes, self.modele, self.temperature = list(classes), modele, temperature
        self.seuil, self.moteur, self.pages, self.noms_fr = seuil, moteur, pages, noms_fr

    def _vecteur(self, etats: np.ndarray, age: int, sexe: str) -> np.ndarray:
        if sexe not in ("F", "M"):
            raise ValueError("Valeur de sexe inattendue : attendu « F » ou « M »")
        x = np.zeros((1, len(self.codes) + 2), dtype=np.float32)
        x[0, : len(self.codes)] = (etats == 1).astype(np.float32)
        x[0, -2], x[0, -1] = age / 100.0, 1.0 if sexe == "M" else 0.0
        return x

    def _justifier(self, pathologie: str, etats: np.ndarray):
        prefixe = self.pages.get(pathologie)
        if prefixe is None:
            return [], [], []
        pour, contre, sources, vus = [], [], [], set()
        for etat, cible in ((1, pour), (2, contre)):
            for j, code in enumerate(self.codes):
                if etats[j] != etat or len(cible) >= MAX_ARGUMENTS:
                    continue
                trouves = self.moteur.rechercher(TERMES[code], k=3, prefixe=f"{prefixe}#")
                for passage, _ in trouves:
                    phrase = _phrase_support(passage.texte, TERMES[code])
                    if phrase and (code, phrase) not in vus:
                        vus.add((code, phrase))
                        lib = self.catalogue[code].libelle_fr
                        debut = (
                            "Signe présent"
                            if etat == 1
                            else "Signe nié, pourtant décrit dans la source"
                        )
                        cible.append(f"{debut} ({lib}) — « {phrase} »")
                        ref = SourceRef(id=passage.id, titre=f"{passage.titre} — {passage.section}",
                                        version=passage.version)  # fmt: skip
                        if ref not in sources:
                            sources.append(ref)
                        break
        return pour, contre, sources

    def analyser(self, texte: str, age: int, sexe: str) -> MedAssistOutput:
        etats = np.asarray(self.extracteur.predict([texte])[0])
        x = self._vecteur(etats, age, sexe)
        probas = apply_temperature(logits_of(self.modele, x), self.temperature)[0]
        ordre = np.argsort(-probas)
        confiance = float(probas[ordre[0]])
        motif = None
        if not signes_du_domaine(texte):
            motif = "hors_domaine"
        elif confiance < self.seuil:
            motif = "confiance_faible"
        abstention = motif is not None
        questions, manquantes = [], [MESSAGE_HORS_DOMAINE]
        if motif != "hors_domaine":
            questions = self._questions(int(ordre[0]), int(ordre[1]), etats)
            manquantes = questions or ["Examen clinique et examens complémentaires à compléter"]
        differentiel = []
        if not abstention:
            for k in ordre[:5]:
                nom = self.classes[int(k)]
                pour, contre, sources = self._justifier(nom, etats)
                differentiel.append(DifferentialItem(
                    pathologie=self.noms_fr.get(nom, nom), probabilite=float(probas[k]),
                    arguments_pour=pour, arguments_contre=contre, sources=sources))  # fmt: skip
        return MedAssistOutput(
            drapeaux_rouges=detecter(texte),
            evidences_extraites=[
                ExtractedEvidence(
                    code=c,
                    libelle=self.catalogue[c].libelle_fr,
                    etat="presente" if e == 1 else "niee",
                )
                for c, e in zip(self.codes, etats, strict=True)
                if e in (1, 2)
            ],  # fmt: skip
            differentiel=differentiel,
            questions_utiles=questions,
            confiance_globale=confiance,
            abstention=abstention,
            motif_abstention=motif,
            informations_manquantes=manquantes if abstention else [],
        )

    def _questions(self, a: int, b: int, etats: np.ndarray) -> list[str]:
        coefs = self.modele.coef_
        choix = questions_discriminantes(coefs, a, b, etats, self.codes, k=3)
        return [self.catalogue[c].libelle_fr for c, ecart in choix if ecart > 0]
