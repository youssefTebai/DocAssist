"""Repère n°0 : lexique de mots-clés + négation à portée limitée (type NegEx), sans apprentissage.

Volontairement simple : c'est le point de comparaison des modèles appris. Les mots-clés sont
écrits indépendamment du générateur de récits (racines courantes, pas ses variantes).
"""

import re
import unicodedata

import numpy as np

MOTS_CLES: dict[str, str] = {
    "E_104": r"hypertension|\bhta\b|haute pression|hypertendu",
    "E_106": r"insuffisan\w* cardiaque|defaillance cardiaque|cardiopathie",
    "E_116": r"rhume|enrhum",
    "E_118": r"pneumonie|pneumopathie",
    "E_123": r"bpco|bronchopneumopathie|obstructive|bronchite chronique",
    "E_124": r"asthm",
    "E_125": r"reflux|\brgo\b",
    "E_129": r"rougeur|lesion|eruption|plaques? rouge|probleme de peau",
    "E_144": r"courbature|myalgie|douleurs? (?:musculaire|diffuse)",
    "E_151": r"gonfl|enflure|oedeme|tumefaction",
    "E_159": r"perte de (?:connaissance|conscience)|syncope|evanoui|perdu connaissance",
    "E_161": r"appetit|inappetence|anorexie|satiete",
    "E_175": r"fatigue|asthenie|malaise",
    "E_181": r"nez (?:bouche|qui coule)|congestion nasale|rhinorrhee|ecoulement nasal|rhinite",
    "E_196": r"\bopere|chirurgi|intervention",
    "E_201": r"\btoux\b|\btousse",
    "E_207": r"grande ville|urbain|agglomeration",
    "E_209": r"vaccin",
    "E_212": r"\bvoix\b|dysphonie|enroue",
    "E_214": r"sifflement|wheezing|sibilant",
    "E_219": r"\bnuit|nocturne",
    "E_220": r"inspir",
    "E_222": r"fumee de cigarette|tabagisme passif|vit avec un fumeur",
    "E_226": r"allerg|atopie",
    "E_227": r"immunodeprim|immunosuppr|immunodepression|deficit immunitaire",
    "E_41": r"contact|cotoye|memes symptomes|cas similaire|collegues",
    "E_45": r"\bsang\b|sanglant|hemoptysie",
    "E_48": r"quatre personnes|4 personnes|cinq|(?:deux|trois) freres",
    "E_49": r"garderie|creche",
    "E_50": r"sueur|transpiration|sudation",
    "E_53": r"douleur|\balgie\b",
    "E_66": r"essouffl|dyspnee|difficulte a respirer|gene respiratoire|souffle court",
    "E_77": r"productive|grasse|expectoration|crachats? (?:colore|purulent|verdatre|jaun)",
    "E_78": r"alcool|ethylisme",
    "E_79": r"\bfum(?:e|eur|euse|ent)\b",
    "E_87": r"(?:famille|mere|pere|familial|proche).{0,30}asthm|asthm\w*.{0,20}(?:famil|proche)",
    "E_88": r"alite|cloue|incapacite",
    "E_91": r"fievre|febrile|temperature",
    "E_94": r"frisson",
    "E_97": r"gorge|odynophagie",
}  # fmt: skip

_DECLENCHEURS = re.compile(
    r"\b(?:pas|sans|aucun|aucune|ni|absence|nie|non|jamais)\b|\bne\b.{0,25}\bpas\b"
)
_FENETRE = 6  # mots avant le mot-clé examinés pour trouver un déclencheur de négation


def normaliser(texte: str) -> str:
    nfd = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn").replace("œ", "oe")


def est_nie(phrase: str, m: re.Match) -> bool:
    """Le mot-clé trouvé en `m` est-il nié (déclencheur dans les mots qui précèdent) ?"""
    avant = " ".join(phrase[: m.start()].split()[-_FENETRE:])
    apres = phrase[m.end() : m.end() + 14]
    verbe_nie = re.search(r"\bne\b\s*$|\bn'\s*$", avant) and re.match(
        r"\w*\s+(?:pas|jamais|plus)\b", apres
    )
    return bool(_DECLENCHEURS.search(avant) or verbe_nie)


class RulesExtractor:
    def __init__(self, codes: list[str]):
        self.codes = list(codes)
        self._motifs = {c: re.compile(MOTS_CLES[c]) for c in codes}

    def fit(self, textes, etats):  # pas d'apprentissage ; signature commune
        return self

    def predict(self, textes: list[str]) -> np.ndarray:
        sortie = np.zeros((len(textes), len(self.codes)), dtype=np.int8)
        for i, texte in enumerate(textes):
            for phrase in re.split(r"[.;!?]", normaliser(texte)):
                for j, code in enumerate(self.codes):
                    m = self._motifs[code].search(phrase)
                    if not m:
                        continue
                    etat = 2 if est_nie(phrase, m) else 1
                    sortie[i, j] = max(sortie[i, j], etat) if sortie[i, j] != 1 else 1
        return sortie
