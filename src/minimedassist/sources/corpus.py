"""Corpus de passages citables (Wikipédia FR, CC BY-SA 4.0) : découpage et chargement."""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    id: str
    titre: str
    version: str
    url: str
    section: str
    texte: str


_TITRE = re.compile(r"^=+\s*(.+?)\s*=+\s*$")


def decouper_passages(
    slug: str, titre: str, version: str, url: str, texte: str, max_mots: int = 120
) -> list[Passage]:
    """Coupe par section puis par blocs d'au plus `max_mots` mots (phrases entières si possible)."""
    section, blocs = "Introduction", []
    courant: list[str] = []
    for ligne in texte.splitlines():
        m = _TITRE.match(ligne.strip())
        if m:
            if courant:
                blocs.append((section, " ".join(courant)))
            section, courant = m.group(1), []
        elif ligne.strip():
            courant.append(ligne.strip())
    if courant:
        blocs.append((section, " ".join(courant)))
    passages: list[Passage] = []
    for section, corps in blocs:
        phrases = re.split(r"(?<=[.!?])\s+", corps)
        morceau: list[str] = []
        for phrase in phrases:
            mots = phrase.split()
            while len(mots) > max_mots:  # phrase trop longue : coupée sur les mots
                if morceau:
                    passages.append(_creer(slug, titre, version, url, section, morceau, passages))
                    morceau = []
                passages.append(
                    _creer(
                        slug, titre, version, url, section, [" ".join(mots[:max_mots])], passages
                    )
                )
                mots = mots[max_mots:]
            phrase = " ".join(mots)
            if morceau and len(" ".join(morceau + [phrase]).split()) > max_mots:
                passages.append(_creer(slug, titre, version, url, section, morceau, passages))
                morceau = []
            if phrase:
                morceau.append(phrase)
        if morceau:
            passages.append(_creer(slug, titre, version, url, section, morceau, passages))
    return passages


def _creer(slug, titre, version, url, section, morceau, deja) -> Passage:
    return Passage(f"{slug}#{len(deja)}", titre, version, url, section, " ".join(morceau))


def charger_corpus(dossier: Path) -> list[Passage]:
    fichiers = sorted(Path(dossier).glob("*.json"))
    fichiers = [f for f in fichiers if f.name != "index.json"]
    if not fichiers:
        raise FileNotFoundError("corpus de sources introuvable : lancer la récupération Wikipédia")
    passages: list[Passage] = []
    for f in fichiers:
        d = json.loads(f.read_text(encoding="utf-8"))
        passages += decouper_passages(d["slug"], d["titre"], str(d["revid"]), d["url"], d["texte"])
    return passages
