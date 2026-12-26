"""Explication rédigée par un LLM local (Ollama), en option.

Le LLM ne décide rien : il reformule un résultat déjà calculé. Il ne reçoit ni le récit du
patient, ni les drapeaux rouges (toujours affichés par les règles). Son texte est contrôlé :
s'il ajoute un signe, un nombre, une maladie ou un traitement, il est refusé et non affiché.
Le contrôle repose sur des mots-clés : il réduit le risque d'invention sans l'éliminer.
"""

import json
import os
import re
import urllib.error
import urllib.request

from minimedassist.nlp.lexicon import LEXIQUE
from minimedassist.nlp.rules import MOTS_CLES, est_nie, normaliser
from minimedassist.schemas import MedAssistOutput

URL = "http://127.0.0.1:11434"  # local uniquement : rien ne sort du PC
MODELE = os.environ.get("MINIMEDASSIST_LLM", "qwen3:4b-instruct")
DELAI = 180  # secondes : génération lente sur processeur

CONSIGNE = (
    "Tu rédiges en français pour un médecin. Reformule les faits fournis en phrases courtes, "
    "sans liste ni titre. Cite les hypothèses avec leur pourcentage, puis tous les signes "
    "présents, puis les signes absents s'il y en a. "
    "Recopie chaque nom d'hypothèse EXACTEMENT, lettre pour lettre, sans développer les sigles. "
    "N'interprète pas : aucun signe, nombre, maladie, cause ou traitement absent des faits. "
)
_TRAITEMENT = re.compile(
    r"antibio\w*|cortico\w*|prescri\w*|trait(?:er|ement)\w*|medicament\w*|posologie|\bdoses?\b"
    r"|\bmg\b|comprimes?|hospitalis\w*|paracetamol|ibuprofene|amoxicilline|chirurgi\w*"
)
_MOTS_COMMUNS = {
    "aigue", "associee", "chronique", "exacerbation", "exacerbe", "infection", "maladie",
    "moyenne", "pulmonaire", "surinfection", "syndrome", "virale",
}  # fmt: skip
# Signes que le lexique exprime par une phrase, ou dont le nom seul serait ambigu (E_118).
_FORMULATIONS = {
    "E_116": "rhume récent",
    "E_118": "antécédent de pneumonie",
    "E_196": "intervention chirurgicale récente",
    "E_207": "vie dans une grande ville",
    "E_209": "vaccins à jour",
    "E_222": "exposition régulière à la fumée de cigarette",
    "E_227": "immunodépression",
    "E_41": "contact avec un cas similaire",
    "E_48": "foyer d'au moins quatre personnes",
    "E_49": "fréquentation d'une garderie",
    "E_79": "statut de fumeur quotidien",
    "E_88": "incapacité de faire ses activités",
}


class OllamaIndisponible(RuntimeError):
    """Ollama arrêté, modèle absent ou réponse inutilisable."""


class ExplicationRefusee(ValueError):
    """Le texte du LLM contient un élément absent des faits."""


def formulation(code: str) -> str:
    """Nom affirmatif d'un signe : aux questions DDXPlus, le LLM répondait, parfois « non »."""
    return _FORMULATIONS.get(code) or LEXIQUE[code].variantes[0].nom


def faits(sortie: MedAssistOutput) -> str:
    """Faits transmis au LLM ; sans les citations, qui contiennent d'autres signes et nombres."""
    lignes = ["Hypothèses proposées par le système :"]
    for d in sortie.differentiel:
        if d.probabilite < 0.01:
            continue
        lignes.append(f"- {d.pathologie} : {d.probabilite * 100:.0f} %")
    for etat, titre in (("presente", "Signes présents"), ("niee", "Signes absents")):
        signes = [formulation(e.code) for e in sortie.evidences_extraites if e.etat == etat]
        if signes:
            lignes += [f"{titre} :"] + [f"- {x}" for x in signes]
        else:
            lignes.append(f"{titre} : aucun")
    return "\n".join(lignes)


def consigne(sortie: MedAssistOutput) -> str:
    """Consigne et forme attendue, limitée à ce que les faits contiennent.

    Lettres neutres : avec de vrais signes en exemple, le modèle les recopiait (récit M02).
    """
    forme = "Le système propose d'abord [A] ([x] %)"
    if sum(d.probabilite >= 0.01 for d in sortie.differentiel) > 1:
        forme += ", puis [B] ([y] %)"
    forme += "."
    if any(e.etat == "presente" for e in sortie.evidences_extraites):
        forme += " Le récit rapporte [signes présents]."
    if absents := sum(e.etat == "niee" for e in sortie.evidences_extraites):
        forme += " Pas de [signe absent]"
        forme += ", pas de [autre signe absent]." if absents > 1 else "."
    return f"{CONSIGNE}Forme : « {forme} »"


def _mots(texte: str) -> set[str]:
    return set(re.findall(r"[a-z]{5,}", normaliser(texte)))


def _codes(texte: str, etat: int) -> set[str]:
    """Signes dits présents (1) ou absents (2) ; une contradiction donne les deux."""
    return {
        code
        for phrase in re.split(r"[.;!?]", normaliser(texte))
        for code, motif in MOTS_CLES.items()
        for m in re.finditer(motif, phrase)
        if est_nie(phrase, m) == (etat == 2)
    }


def controler(texte: str, sortie: MedAssistOutput, autres_pathologies: list[str] = ()) -> None:
    """Lève ExplicationRefusee si le texte dit autre chose que les faits."""
    if not texte.strip():
        raise ExplicationRefusee("texte vide")
    base, norme = faits(sortie), normaliser(texte)
    if re.search(r"l'utilisateur|\bthe user\b|</?think>", norme):
        raise ExplicationRefusee("raisonnement du modèle au lieu d'une explication")
    if re.search(r"\?|\b(?:oui|non)\b", norme):  # « perdu conscience? non » : sens incontrôlable
        raise ExplicationRefusee("question ou réponse par oui/non au lieu d'une phrase")

    nombre = r"\d+(?:[.,]\d+)?"
    if inconnus := set(re.findall(nombre, texte)) - set(re.findall(nombre, base)):
        raise ExplicationRefusee(f"nombre absent des faits : {', '.join(sorted(inconnus))}")
    for rang, d in enumerate(sortie.differentiel):
        nom = re.escape(normaliser(d.pathologie))
        exact = re.search(rf"{nom}\W{{0,4}}{d.probabilite * 100:.0f}\s*%", norme)
        cite = re.search(rf"{nom}\W{{0,4}}\d", norme)
        if not exact and (rang == 0 or cite):
            raise ExplicationRefusee("hypothèse citée sans son nom exact ou son pourcentage")
    for m in _TRAITEMENT.finditer(norme):
        if m.group() not in normaliser(base):
            raise ExplicationRefusee(f"traitement ou conseil ajouté : {m.group()}")
    ailleurs = set().union(*(_mots(p) for p in autres_pathologies)) - _MOTS_COMMUNS - _mots(base)
    if ajoutees := ailleurs & _mots(texte):
        raise ExplicationRefusee(f"maladie absente des faits : {', '.join(sorted(ajoutees))}")

    # Signes : on retire d'abord les hypothèses « nom (x %) », dont le nom contient des mots-clés.
    for d in sorted(sortie.differentiel, key=lambda d: -len(d.pathologie)):
        norme = re.sub(rf"{re.escape(normaliser(d.pathologie))}\W{{0,4}}\d+\s*%", " ", norme)
    for etat, valeur in ((1, "presente"), (2, "niee")):
        attendus = {e.code for e in sortie.evidences_extraites if e.etat == valeur}
        permis = set(attendus)
        if attendus & {"E_97", "E_220"}:  # mal de gorge, douleur à l'inspiration : « douleur »
            permis.add("E_53")
        for code in attendus:  # une formulation peut couvrir plusieurs mots-clés
            permis |= _codes(formulation(code), 1)
        dits = _codes(norme, etat)
        if ajoutes := dits - permis:
            mots = ", ".join(formulation(c) for c in sorted(ajoutes))
            raise ExplicationRefusee(f"signe absent des faits ou inversé : {mots}")
        if oublies := attendus - dits:
            mots = ", ".join(formulation(c) for c in sorted(oublies))
            raise ExplicationRefusee(f"signe oublié : {mots}")


def _generer(systeme: str, invite: str) -> str:
    corps = {
        "model": MODELE,
        "messages": [{"role": "system", "content": systeme}, {"role": "user", "content": invite}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 300},
    }
    requete = urllib.request.Request(
        f"{URL}/api/chat", json.dumps(corps).encode(), {"Content-Type": "application/json"}
    )
    sans_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with sans_proxy.open(requete, timeout=DELAI) as r:
            reponse = json.loads(r.read())
            texte = reponse["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise OllamaIndisponible(
                f"Modèle {MODELE} absent : lancer « ollama pull {MODELE} »."
            ) from None
        raise OllamaIndisponible(f"Ollama a renvoyé une erreur ({e.code}).") from None
    except (OSError, KeyError, ValueError):
        raise OllamaIndisponible(
            "Ollama ne répond pas : l'installer ou le démarrer (voir README)."
        ) from None
    if reponse.get("done_reason") == "length":
        raise OllamaIndisponible(f"Texte du modèle {MODELE} trop long et coupé : non affiché.")
    return texte


def expliquer(sortie: MedAssistOutput, autres_pathologies: list[str] = ()) -> str:
    if sortie.abstention or not sortie.differentiel:
        raise ValueError("Pas d'explication en cas d'abstention.")
    texte = _generer(consigne(sortie), faits(sortie))
    controler(texte, sortie, autres_pathologies)
    return texte
