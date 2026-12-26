"""Lexique des 40 evidences gelées : variantes de formulation en français clinique.

Deux types de variantes : un groupe nominal (« toux », f) inséré dans des cadres de phrase,
ou un prédicat complet (positif / négatif) pour les evidences qui ne sont pas des noms.
Environ 30 % des variantes sont réservées à la validation/au test (`reserve=True`) :
le jeu d'entraînement ne les voit jamais (évalue la généralisation lexicale).
Balises : {e} = « e » si femme ; {ne} = « ne » si femme ; {fumeur} = fumeur / fumeuse.
Écrit par l'assistant, à relire par un médecin : ce n'est pas du texte clinique réel.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Variante:
    nom: str = ""
    genre: str = "f"
    positif: str = ""
    negatif: str = ""
    reserve: bool = False


@dataclass(frozen=True)
class EntreeLexique:
    code: str
    est_antecedent: bool
    variantes: tuple[Variante, ...]


def _reserve(indice: int) -> bool:
    return indice >= 2 and indice % 3 == 2


def _noms(code: str, antecedent: bool, noms: list[tuple[str, str]]) -> EntreeLexique:
    variantes = tuple(Variante(nom=n, genre=g, reserve=_reserve(i)) for i, (n, g) in enumerate(noms))
    return EntreeLexique(code, antecedent, variantes)


def _preds(code: str, antecedent: bool, preds: list[tuple[str, str]]) -> EntreeLexique:
    variantes = tuple(
        Variante(positif=p, negatif=n, reserve=_reserve(i)) for i, (p, n) in enumerate(preds)
    )
    return EntreeLexique(code, antecedent, variantes)


_ENTREES = [
    # --- symptômes -------------------------------------------------------------------------
    _noms("E_129", False, [("rougeurs cutanées", "fp"), ("lésions de la peau", "fp"),
                           ("éruption cutanée", "f"), ("problème de peau", "m")]),
    _noms("E_144", False, [("douleurs musculaires", "fp"), ("myalgies", "fp"),
                           ("courbatures", "fp"), ("douleurs diffuses dans les muscles", "fp")]),
    _noms("E_151", False, [("gonflement", "m"), ("enflure", "f"), ("œdème", "m"),
                           ("tuméfaction", "f")]),
    _noms("E_159", False, [("perte de connaissance", "f"), ("syncope", "f"),
                           ("évanouissement", "m"), ("perte de conscience", "f")]),
    _noms("E_161", False, [("perte d'appétit", "f"), ("inappétence", "f"), ("anorexie", "f"),
                           ("satiété précoce", "f")]),
    _noms("E_175", False, [("fatigue", "f"), ("asthénie", "f"), ("malaise général", "m"),
                           ("fatigue générale", "f")]),
    _noms("E_181", False, [("congestion nasale", "f"), ("nez bouché", "m"),
                           ("rhinorrhée claire", "f"), ("écoulement nasal", "m")]),
    _noms("E_201", False, [("toux", "f"), ("toux sèche", "f"), ("quintes de toux", "fp"),
                           ("toux persistante", "f")]),
    _noms("E_212", False, [("modification de la voix", "f"), ("voix éteinte", "f"),
                           ("dysphonie", "f"), ("voix rauque", "f")]),
    _noms("E_214", False, [("sifflements respiratoires", "mp"), ("wheezing", "m"),
                           ("sifflement expiratoire", "m"), ("sibilants", "mp")]),
    _noms("E_219", False, [("recrudescence nocturne des symptômes", "f"),
                           ("aggravation nocturne des symptômes", "f"),
                           ("symptômes pires la nuit", "mp"), ("gêne nocturne", "f")]),
    _noms("E_220", False, [("douleur thoracique à l'inspiration profonde", "f"),
                           ("douleur pleurétique", "f"), ("point de côté à l'inspiration", "m"),
                           ("douleur majorée à l'inspiration", "f")]),
    _noms("E_45", False, [("crachats sanglants", "mp"), ("hémoptysie", "f"),
                          ("sang dans les crachats", "m"), ("crachats teintés de sang", "mp")]),
    _noms("E_50", False, [("sueurs abondantes", "fp"), ("sueurs profuses", "fp"),
                          ("hypersudation", "f"), ("transpiration importante", "f")]),
    _noms("E_53", False, [("douleur", "f"), ("algie", "f"), ("douleur localisée", "f"),
                          ("douleur associée au motif de consultation", "f")]),
    _noms("E_66", False, [("essoufflement", "m"), ("dyspnée", "f"),
                          ("difficulté à respirer", "f"), ("gêne respiratoire", "f"),
                          ("souffle court", "m")]),
    _noms("E_77", False, [("toux productive", "f"), ("toux grasse", "f"),
                          ("expectorations abondantes", "fp"), ("crachats colorés", "mp")]),
    _preds("E_88", False, [("est alité{e} toute la journée", "n'est pas alité{e}"),
                           ("est cloué{e} au lit", "n'est pas cloué{e} au lit"),
                           ("est dans l'incapacité de faire ses activités",
                            "n'est pas dans l'incapacité de faire ses activités")]),
    _noms("E_91", False, [("fièvre", "f"), ("température élevée", "f"), ("état fébrile", "m"),
                          ("accès de fièvre", "m")]),
    _noms("E_94", False, [("frissons", "mp"), ("épisodes de frissons", "mp"),
                          ("frissonnements", "mp"), ("frissons intenses", "mp")]),
    _noms("E_97", False, [("mal de gorge", "m"), ("douleur à la gorge", "f"),
                          ("gorge douloureuse", "f"), ("odynophagie", "f")]),
    # --- antécédents / facteurs ---------------------------------------------------------------
    _noms("E_104", True, [("hypertension artérielle", "f"), ("HTA", "f"),
                          ("hypertension traitée", "f"), ("haute pression", "f")]),
    _noms("E_106", True, [("insuffisance cardiaque", "f"), ("insuffisance cardiaque chronique", "f"),
                          ("défaillance cardiaque", "f"), ("cardiopathie décompensée", "f")]),
    _preds("E_116", True, [("a eu un rhume ces deux dernières semaines",
                            "n'a pas eu de rhume ces deux dernières semaines"),
                           ("a fait un rhume récemment", "n'a pas fait de rhume récemment"),
                           ("a été enrhumé{e} dernièrement", "n'a pas été enrhumé{e} dernièrement")]),
    _noms("E_118", True, [("pneumonie", "f"), ("pneumopathie", "f"), ("pneumonie antérieure", "f"),
                          ("épisode de pneumonie", "m")]),
    _noms("E_123", True, [("BPCO", "f"), ("bronchopneumopathie chronique obstructive", "f"),
                          ("maladie pulmonaire obstructive chronique", "f"),
                          ("bronchite chronique obstructive", "f")]),
    _noms("E_124", True, [("asthme", "m"), ("asthme connu", "m"), ("maladie asthmatique", "f"),
                          ("traitement bronchodilatateur", "m")]),
    _noms("E_125", True, [("reflux gastro-œsophagien", "m"), ("RGO", "m"), ("reflux acide", "m"),
                          ("remontées acides chroniques", "fp")]),
    _preds("E_196", True, [("a été opéré{e} le mois dernier", "n'a pas été opéré{e} récemment"),
                           ("a subi une intervention chirurgicale dans le dernier mois",
                            "n'a subi aucune intervention chirurgicale récente"),
                           ("a eu une chirurgie récente", "n'a pas eu de chirurgie récente")]),
    _preds("E_207", True, [("vit dans une grande ville", "ne vit pas dans une grande ville"),
                           ("habite en milieu urbain", "n'habite pas en milieu urbain"),
                           ("réside dans une grande agglomération",
                            "ne réside pas dans une grande agglomération")]),
    _preds("E_209", True, [("a ses vaccins à jour", "n'a pas ses vaccins à jour"),
                           ("est à jour de ses vaccinations", "n'est pas à jour de ses vaccinations"),
                           ("a un calendrier vaccinal à jour",
                            "n'a pas un calendrier vaccinal à jour")]),
    _preds("E_222", True, [("est exposé{e} régulièrement à la fumée de cigarette",
                            "n'est pas exposé{e} à la fumée de cigarette"),
                           ("vit avec un fumeur", "ne vit pas avec un fumeur"),
                           ("subit un tabagisme passif", "ne subit pas de tabagisme passif")]),
    _noms("E_226", True, [("terrain allergique", "m"), ("allergies courantes", "fp"),
                          ("tendance aux allergies", "f"), ("atopie", "f")]),
    _preds("E_227", True, [("est immunodéprimé{e}", "n'est pas immunodéprimé{e}"),
                           ("est immunosupprimé{e}", "n'est pas immunosupprimé{e}"),
                           ("présente une immunodépression", "ne présente pas d'immunodépression"),
                           ("a un déficit immunitaire", "n'a pas de déficit immunitaire")]),
    _preds("E_41", True, [("a été en contact avec une personne ayant les mêmes symptômes",
                           "n'a pas été en contact avec une personne ayant les mêmes symptômes"),
                          ("a côtoyé une personne malade récemment",
                           "n'a pas côtoyé de personne malade récemment"),
                          ("a un contact avec un cas similaire",
                           "n'a pas de contact avec un cas similaire")]),
    _preds("E_48", True, [("vit avec au moins quatre personnes",
                           "ne vit pas avec quatre personnes ou plus"),
                          ("habite dans un foyer d'au moins quatre personnes",
                           "n'habite pas dans un foyer de quatre personnes ou plus"),
                          ("partage son domicile avec quatre personnes ou plus",
                           "ne partage pas son domicile avec quatre personnes ou plus")]),
    _preds("E_49", True, [("fréquente une garderie", "ne fréquente pas de garderie"),
                          ("travaille en crèche", "ne travaille pas en crèche"),
                          ("est en collectivité (garderie)", "n'est pas en collectivité")]),
    _noms("E_78", True, [("consommation excessive d'alcool", "f"), ("alcoolisme", "m"),
                         ("dépendance à l'alcool", "f"), ("éthylisme chronique", "m")]),
    _preds("E_79", True, [("fume quotidiennement", "ne fume pas"),
                          ("est {fumeur} quotidien{ne}", "n'est pas {fumeur}"),
                          ("fume tous les jours", "ne fume pas du tout"),
                          ("fume des cigarettes chaque jour", "ne fume pas de cigarettes")]),
    _noms("E_87", True, [("asthme familial", "m"), ("asthme dans la famille", "m"),
                         ("antécédents familiaux d'asthme", "mp"), ("asthme chez un proche", "m")]),
]

# Noms dénombrables : pas de partitif (« du nez bouché » est fautif) -> article indéfini.
DENOMBRABLES = {
    "nez bouché", "accès de fièvre", "problème de peau", "état fébrile", "évanouissement",
    "syncope", "point de côté à l'inspiration", "épisode de pneumonie", "souffle court",
    "recrudescence nocturne des symptômes", "aggravation nocturne des symptômes",
    "algie", "température élevée", "éruption cutanée", "sifflement expiratoire",
    "gonflement", "œdème", "tuméfaction", "épisodes de frissons", "traitement bronchodilatateur",
    "écoulement nasal", "perte de connaissance", "perte de conscience", "modification de la voix",
}  # fmt: skip

LEXIQUE: dict[str, EntreeLexique] = {e.code: e for e in _ENTREES}
