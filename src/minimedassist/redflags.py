"""Drapeaux rouges : règles déterministes (aucun modèle appris), négation et ambiguïté gérées.

Règles pédagogiques de pneumologie/ORL, à valider par un médecin avant tout usage réel.
Chaque règle = un ou plusieurs groupes de motifs, tous requis ; chaque groupe doit être
trouvé sous forme NON niée dans le texte. Une négation incertaine (« pas sûr », « à
vérifier ») déclenche une alerte prudente marquée « mention ambiguë ».
"""

import re
from dataclasses import dataclass

from minimedassist.nlp.rules import normaliser
from minimedassist.schemas import RedFlag

_NEGATION = re.compile(
    r"\b(?:pas|sans|aucun|aucune|ni|absence|nie|jamais)\b|\bne\b.{0,25}\bpas\b"
)
_AMBIGU = re.compile(
    r"pas (?:sur|certain|vraiment)|a verifier|peut.?etre|difficile a (?:dire|savoir)|"
    r"je ne sais pas|doute|incertain|a confirmer"
)
_FENETRE = 6


@dataclass(frozen=True)
class Regle:
    id: str
    signe: str
    action: str
    groupes: tuple[str, ...]  # motifs sur texte normalisé ; tous requis
    # Autres combinaisons possibles (OU) : une seule alerte par règle, même si plusieurs conviennent.
    variantes: tuple[tuple[str, ...], ...] = ()


REGLES: tuple[Regle, ...] = (
    Regle("RF01_DETRESSE_RESPIRATOIRE", "Détresse respiratoire",
          "Appeler le 15 (SAMU) ; oxygénothérapie ; surveillance continue.",
          (r"detresse respiratoire|cyanos|levres bleues|tirage|ne (?:peut|arrive) pas (?:parler|finir)"
           r"|sature\w* (?:a|de)? ?(?:[0-8]\d)\b|saturation (?:a |de )?(?:[0-8]\d)\b|spo2 (?:a |de )?[0-8]\d\b",)),
    Regle("RF02_HEMOPTYSIE", "Hémoptysie (sang dans les crachats)",
          "Avis médical urgent ; chercher embolie, infection grave, néoplasie.",
          (r"hemoptysie|crachats? sanglant|sang dans les crachats|crache du sang|crachats? (?:avec|teinte\w* de) sang",)),
    Regle("RF03_EMBOLIE_SUSPECTE", "Suspicion d'embolie pulmonaire",
          "Évaluer la probabilité clinique (Wells) ; D-dimères / angioscanner selon le score.",
          (r"essouffl\w* (?:brutal|soudain|aigu)|dyspnee (?:brutale|soudaine|aigue)|douleur thoracique",
           r"jambe (?:gonflee|rouge|douloureuse)|mollet|phlebite|\bvol\b|apres (?:une |l')?(?:operation|chirurgie)"
           r"|opere\w*(?: \w+){0,4} (?:il y a|le mois)|immobilis"),
          # Douleur à l'inspiration + essoufflement (même non brutal) + facteur de risque.
          variantes=((r"(?:douleur|\bmal\b|point de cote)[^,]{0,40}inspir"
                      r"|douleur[^,]{0,40}respir(?:e\b|ation)|douleur pleur",
                      r"essouffl|dyspnee|gene respiratoire|difficulte\w* (?:a )?respir|souffle court"
                      r"|\bmal a respirer",
                      r"jambe (?:gonflee|rouge|douloureuse)|mollet|phlebite|\bvol\b|immobilis"
                      r"|(?:opere\w*|operation|chirurgie|intervention chirurgicale)(?: \w+){0,4}"
                      r" (?:recemment|recente|le mois dernier|la semaine derniere"
                      r"|il y a (?!\w+ (?:ans?|annees?)\b|\w+ (?:dizaine|vingtaine) d'annees))"),)),
    Regle("RF04_EPIGLOTTITE", "Suspicion d'épiglottite",
          "Urgence ORL/réanimation ; ne pas examiner la gorge à l'abaisse-langue ; sécuriser les voies aériennes.",
          (r"impossibilite d'avaler|bave|ne peut plus avaler|voix etouffee|position assise penchee",
           r"fievre|febrile|temperature")),
    Regle("RF05_STRIDOR", "Stridor ou toux aboyante avec gêne respiratoire",
          "Évaluer la gravité (croup, corps étranger) ; avis urgent.",
          (r"stridor|cornage",),
          variantes=((r"toux aboyante",
                      r"gene respiratoire|difficulte\w* (?:a )?respir|essouffl|dyspnee|detresse|tirage"
                      r"|respire (?:mal|difficilement|vite)"),)),
    Regle("RF06_OAP", "Suspicion d'œdème aigu du poumon",
          "Urgence cardiologique/réanimation ; oxygène ; diurétiques selon avis médical.",
          (r"orthopnee|dort assis|expectoration mousseuse|crachats? mousseux",)),
    Regle("RF07_SYNCOPE_DYSPNEE", "Perte de connaissance avec essoufflement ou douleur thoracique",
          "Éliminer embolie pulmonaire, trouble du rythme, syndrome coronarien : urgences.",
          (r"perte de connaissance|perdu connaissance|syncope|evanoui",
           r"essouffl|dyspnee|douleur (?:thoracique|a la poitrine)|oppression")),
    Regle("RF08_SIGNES_DE_GRAVITE", "Signes de gravité (confusion, hypotension, marbrures)",
          "Rechercher un sepsis ; orientation urgente.",
          (r"confusion|desoriente|marbrure|hypotension|tension (?:tres )?basse|obnubil",)),
    Regle("RF09_NOURRISSON_FEBRILE", "Nourrisson de moins de 3 mois avec fièvre",
          "Avis pédiatrique urgent (même sans autre signe).",
          (r"nourrisson de (?:(?:[1-9]|[1-8]\d|90) jours?|(?:[1-9]|1[0-2]) semaines?|[12] mois)"
           r"|\b(?:[1-9]|1[0-2]) semaines? de vie",
           r"fievre|febrile|temperature")),
    Regle("RF10_ASTHME_GRAVE", "Crise d'asthme grave",
          "Urgence : bronchodilatateurs répétés, oxygène, corticoïdes ; appeler le 15 si échec.",
          (r"asthm",
           r"silence auscultatoire|ne (?:peut|arrive) pas (?:parler|finir)|sans effet|aucune amelioration"
           r"|ne repond pas au (?:bronchodilatateur|salbutamol|ventoline)")),
)  # fmt: skip


def _nie(phrase: str, debut: int) -> bool:
    avant = " ".join(phrase[:debut].split()[-_FENETRE:])
    return bool(_NEGATION.search(avant))


def _trouver(phrases: list[str], motif: str):
    """('present'|'ambigu'|None, extrait). Un indice d'incertitude dans la phrase prime sur
    la négation : on préfère une alerte prudente à un silence."""
    for phrase in phrases:
        for m in re.finditer(motif, phrase):
            if _AMBIGU.search(phrase):
                return "ambigu", m.group()
            if not _nie(phrase, m.start()):
                return "present", m.group()
    return None, None


def detecter(texte: str) -> list[RedFlag]:
    phrases = [p for p in re.split(r"[.;!?]", normaliser(texte)) if p.strip()]
    alertes: list[RedFlag] = []
    for regle in REGLES:
        etats = None
        for combinaison in (regle.groupes, *regle.variantes):
            candidats = [_trouver(phrases, g) for g in combinaison]
            if all(e is not None for e, _ in candidats):
                etats = candidats
                break
        if etats is None:
            continue
        extrait = " + ".join(x for _, x in etats)
        ambigu = any(e == "ambigu" for e, _ in etats)
        signe = f"{regle.signe} : « {extrait} »" + (" (mention ambiguë — à vérifier)" if ambigu else "")
        alertes.append(RedFlag(signe=signe, action=regle.action, regle=regle.id))
    return alertes
