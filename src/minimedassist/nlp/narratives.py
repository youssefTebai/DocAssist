"""Générateur de récits cliniques français à partir d'evidences DDXPlus (étiquettes exactes).

Chaque patient donne UN récit déterministe (graine + row_id). Les états par evidence sont :
0 non mentionnée, 1 présente, 2 niée. Les evidences présentes dans les données mais omises
du récit (p_omission) sont étiquetées « non mentionnée » : l'étiquette suit le texte.
Les evidences niées sont des evidences ABSENTES des données, choisies selon leur prévalence.
Le mode « train » n'utilise ni les variantes lexicales ni les cadres de phrase réservés.
"""

import random
import re
import unicodedata

from minimedassist.nlp import grammar
from minimedassist.nlp.lexicon import DENOMBRABLES, LEXIQUE, Variante

ABSENTE, PRESENTE, NIEE = 0, 1, 2
P_OMISSION = 0.08
P_FAUTE = 0.15
P_SANS_ACCENT = 0.08
P_GROUPER = 0.5
NEGATIONS_MIN, NEGATIONS_MAX = 2, 7

# (modèle, forme du groupe nominal, mode) ; mode : "un" = 1 élément ou groupe, "ni" = groupe >= 2
_SYMPTOME_POS = [
    ("{S} présente {X}.", "part", "un"), ("{S} présente {X}.", "indef", "un"),
    ("{S} se plaint {X}.", "de_indef", "un"), ("{S} signale {X}.", "indef", "un"),
    ("{S} rapporte {X}.", "part", "un"), ("{S} décrit {X}.", "indef", "un"),
    ("Consultation pour {X}.", "indef", "un"), ("{S} ressent {X}.", "part", "un"),
    ("{S} a {X}.", "part", "un"), ("{S} est gêné{e} par {X}.", "def", "un"),
    ("On note {X}.", "indef", "un"),
]  # fmt: skip
_SYMPTOME_NEG = [
    ("{S} ne présente pas {X}.", "de_nom", "un"), ("{S} n'a pas {X}.", "de_nom", "un"),
    ("Pas {X}.", "de_nom", "un"), ("Sans {X}.", "nom", "un"),
    ("{S} ne se plaint pas {X}.", "part", "un"), ("Absence {X}.", "de_nom", "un"),
    ("{S} ne rapporte pas {X}.", "de_nom", "un"), ("{S} nie {X}.", "def", "un"),
    ("{S} ne présente ni {X}.", "nom", "ni"), ("{S} n'a ni {X}.", "nom", "ni"),
    ("{S} ne présente {X}.", "aucun", "un"),
]  # fmt: skip
_ANTECEDENT_POS = [
    ("Antécédent {X}.", "de_nom", "un"), ("ATCD : {X}.", "nom", "un"),
    ("Notion {X}.", "de_nom", "un"), ("{S} est connu{e} pour {X}.", "indef", "un"),
    ("{S} a des antécédents {X}.", "de_nom", "un"),
    ("Dans les antécédents, on retrouve {X}.", "def", "un"),
]  # fmt: skip
_ANTECEDENT_NEG = [
    ("Pas d'antécédent {X}.", "de_nom", "un"), ("Aucun antécédent {X}.", "de_nom", "un"),
    ("Pas de notion {X}.", "de_nom", "un"), ("Sans antécédent {X}.", "de_nom", "un"),
    ("{S} ne rapporte aucun antécédent {X}.", "de_nom", "un"),
    ("ATCD : pas {X}.", "de_nom", "un"), ("{S} n'est pas connu{e} pour {X}.", "indef", "un"),
]  # fmt: skip
_PREDICAT = [
    "{S} {P}.", "Par ailleurs, {s} {P}.", "On note qu'{s} {P}.", "{S} {P}, précise-t-on.",
    "À noter : {s} {P}.", "Il est précisé qu'{s} {P}.",
]  # fmt: skip

_OUVERTURES_ADULTE = {
    "F": ["Femme de {a} ans.", "Patiente de {a} ans, vue en consultation.", "{a} ans, femme.",
          "Patiente âgée de {a} ans qui consulte."],
    "M": ["Homme de {a} ans.", "Patient de {a} ans, vu en consultation.", "{a} ans, homme.",
          "Patient âgé de {a} ans qui consulte."],
}  # fmt: skip
_OUVERTURES_ENFANT = {
    "F": ["Fille de {a} ans.", "Enfant de {a} ans, une fille, vue en consultation.",
          "Petite fille de {a} ans."],
    "M": ["Garçon de {a} ans.", "Enfant de {a} ans, un garçon, vu en consultation.",
          "Petit garçon de {a} ans."],
}  # fmt: skip
_CONNECTEURS = ["", "", "", "De plus, ", "Par ailleurs, ", "Également, ", "En outre, "]


def _cadres(cadres: list, mode: str) -> list:
    """Cadres utilisables : en « train », on retire ceux d'indice 2, 5, 8… (réservés)."""
    if mode == "eval":
        return cadres
    return [c for i, c in enumerate(cadres) if not (i >= 2 and i % 3 == 2)]


def _forme(nom: str, genre: str, forme: str) -> str | None:
    f = {
        "part": grammar.partitif, "indef": grammar.indefini, "def": grammar.defini,
        "de_indef": grammar.de_indefini, "aucun": grammar.aucun,
    }  # fmt: skip
    if forme == "nom":
        return nom
    if forme == "de_nom":
        return grammar.de_nom(nom)
    return f[forme](nom, genre)


def _balises(texte: str, sexe: str) -> str:
    f = sexe == "F"
    texte = texte.replace("{fumeur}", "fumeuse" if f else "fumeur")
    texte = texte.replace("{ne}", "ne" if f else "")
    return texte.replace("{e}", "e" if f else "")


def _phrase_np(
    items: list[tuple[str, Variante]], cadre: tuple, sexe: str, negatif: bool
) -> str | None:
    modele, forme, _ = cadre
    parties = []
    for _, v in items:
        forme_v = "indef" if forme == "part" and v.nom in DENOMBRABLES else forme
        p = _forme(v.nom, v.genre, forme_v)
        if p is None:
            return None
        parties.append(p)
    if len(parties) == 1:
        x = parties[0]
    elif " ni {X}" in modele:
        x = " ni ".join(parties)
    else:
        x = grammar.enumerer(parties, "ni" if negatif else "et")
    return _balises(modele.replace("{X}", x), sexe)


def _phrase_pred(variante: Variante, etat: int, rng: random.Random, sexe: str) -> str:
    pron = "elle" if sexe == "F" else "il"
    texte = variante.positif if etat == PRESENTE else variante.negatif
    cadre = rng.choice(_PREDICAT)
    cadre = cadre.replace("{S}", pron.capitalize()).replace("{s}", pron)
    return _balises(cadre.replace("{P}", texte), sexe)


def _ouverture(age: int, sexe: str, rng: random.Random) -> str:
    if age == 0:
        return rng.choice(["Nourrisson de moins d'un an.", "Nourrisson, moins de un an."])
    base = _OUVERTURES_ENFANT if age < 15 else _OUVERTURES_ADULTE
    phrase = rng.choice(base[sexe]).format(a=age)
    return phrase.replace("1 ans", "1 an") if age == 1 else phrase


def _faute(texte: str, rng: random.Random) -> str:
    mots = [m for m in re.finditer(r"[A-Za-zÀ-ÿ]{7,}", texte)]
    if not mots:
        return texte
    m = rng.choice(mots)
    mot = m.group()
    i = rng.randrange(1, len(mot) - 2)
    return texte[: m.start()] + mot[:i] + mot[i + 1] + mot[i] + mot[i + 2 :] + texte[m.end() :]


def _sans_accent(texte: str) -> str:
    nfd = unicodedata.normalize("NFD", texte)
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn").replace("œ", "oe")


def generate_narrative(
    *,
    row_id: int,
    age: int,
    sex: str,
    present: set[str],
    codes: list[str],
    prevalence: dict[str, float],
    mode: str,
    seed: int,
) -> tuple[str, dict[str, int]]:
    """Retourne (récit, états par code). `mode` : « train » (sans réservé) ou « eval »."""
    if mode not in ("train", "eval"):
        raise ValueError("mode inconnu : attendu « train » ou « eval »")
    inconnus = sorted(c for c in present if c not in codes)
    if inconnus:
        raise ValueError(f"evidence inconnue : {', '.join(inconnus)}")
    rng = random.Random(f"{seed}-{row_id}")
    etats = {c: ABSENTE for c in codes}

    mentions: list[tuple[str, int]] = []
    for code in sorted(present):
        if rng.random() >= P_OMISSION:
            mentions.append((code, PRESENTE))
    absentes = sorted(c for c in codes if c not in present)
    k = min(rng.randint(NEGATIONS_MIN, NEGATIONS_MAX), len(absentes))
    poids = [max(prevalence.get(c, 0.01), 0.01) for c in absentes]
    choisies: list[str] = []
    while len(choisies) < k:
        c = rng.choices(absentes, weights=poids)[0]
        if c not in choisies:
            choisies.append(c)
    mentions += [(c, NIEE) for c in sorted(choisies)]
    for code, etat in mentions:
        etats[code] = etat

    def variante(code: str) -> Variante:
        pool = [v for v in LEXIQUE[code].variantes if mode == "eval" or not v.reserve]
        return rng.choice(pool)

    symptomes = [(c, e) for c, e in mentions if not LEXIQUE[c].est_antecedent]
    antecedents = [(c, e) for c, e in mentions if LEXIQUE[c].est_antecedent]
    rng.shuffle(symptomes)
    rng.shuffle(antecedents)
    blocs = symptomes + antecedents if rng.random() < 0.6 else rng.sample(mentions, len(mentions))

    phrases = [_ouverture(age, sex, rng)]
    pron = "Elle" if sex == "F" else "Il"
    i = 0
    while i < len(blocs):
        code, etat = blocs[i]
        v = variante(code)
        if v.positif:  # prédicat
            phrases.append(_phrase_pred(v, etat, rng, sex))
            i += 1
            continue
        groupe = [(code, v)]
        if rng.random() < P_GROUPER:
            j = i + 1
            while j < len(blocs) and len(groupe) < 3:
                c2, e2 = blocs[j]
                if e2 != etat or LEXIQUE[c2].est_antecedent != LEXIQUE[code].est_antecedent:
                    break
                v2 = variante(c2)
                if v2.positif:
                    break
                groupe.append((c2, v2))
                j += 1
        antecedent = LEXIQUE[code].est_antecedent
        liste = {
            (False, PRESENTE): _SYMPTOME_POS, (False, NIEE): _SYMPTOME_NEG,
            (True, PRESENTE): _ANTECEDENT_POS, (True, NIEE): _ANTECEDENT_NEG,
        }[(antecedent, etat)]  # fmt: skip
        utilisables = [c for c in _cadres(liste, mode) if (c[2] != "ni" or len(groupe) > 1)]
        phrase = None
        while phrase is None:
            cadre = rng.choice(utilisables)
            phrase = _phrase_np(groupe, cadre, sex, etat == NIEE)
            if phrase is None and len(groupe) > 1:
                groupe = groupe[:1]
            elif phrase is None:
                utilisables = [c for c in utilisables if c[1] != "aucun"]
        phrase = phrase.replace("{S}", pron)
        phrases.append(phrase)
        i += len(groupe)

    # connecteurs légers entre phrases (jamais sur l'ouverture)
    finales = [phrases[0]]
    for p in phrases[1:]:
        c = rng.choice(_CONNECTEURS)
        if p.startswith(("Par ailleurs", "À noter")):
            c = ""
        if c and not p.startswith("ATCD"):
            p = p[0].lower() + p[1:]
        finales.append(c + p)
    texte = " ".join(finales)
    if rng.random() < P_FAUTE:
        texte = _faute(texte, rng)
    if rng.random() < P_SANS_ACCENT:
        texte = _sans_accent(texte)
    return texte, etats
