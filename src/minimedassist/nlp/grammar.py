"""Accords et déterminants français pour fabriquer des groupes nominaux (sans dépendance)."""

_VOYELLES = set("aeiouyàâäéèêëîïôöùûüœh")


def _vocalique(nom: str) -> bool:
    return nom[0].lower() in _VOYELLES


def _pluriel(genre: str) -> bool:
    return genre.endswith("p")


def de_nom(nom: str) -> str:
    """« de toux », « d'asthme » : après « pas », « sans antécédent », etc."""
    return f"d'{nom}" if _vocalique(nom) else f"de {nom}"


def partitif(nom: str, genre: str) -> str:
    """« de la toux », « du RGO », « de l'asthme », « des frissons »."""
    if _pluriel(genre):
        return f"des {nom}"
    if _vocalique(nom):
        return f"de l'{nom}"
    return f"du {nom}" if genre == "m" else f"de la {nom}"


def indefini(nom: str, genre: str) -> str:
    if _pluriel(genre):
        return f"des {nom}"
    return f"un {nom}" if genre == "m" else f"une {nom}"


def defini(nom: str, genre: str) -> str:
    if _pluriel(genre):
        return f"les {nom}"
    if _vocalique(nom):
        return f"l'{nom}"
    return f"le {nom}" if genre == "m" else f"la {nom}"


def de_indefini(nom: str, genre: str) -> str:
    """« d'une toux », « d'un asthme », « de frissons »."""
    if _pluriel(genre):
        return de_nom(nom)
    return f"d'un {nom}" if genre == "m" else f"d'une {nom}"


def aucun(nom: str, genre: str) -> str | None:
    """« aucune toux » ; None au pluriel (la forme n'existe pas sans changer le sens)."""
    if _pluriel(genre):
        return None
    return f"aucun {nom}" if genre == "m" else f"aucune {nom}"


def enumerer(elements: list[str], separateur: str = "et") -> str:
    """« A », « A et B », « A, B et C »."""
    if len(elements) == 1:
        return elements[0]
    return ", ".join(elements[:-1]) + f" {separateur} " + elements[-1]
