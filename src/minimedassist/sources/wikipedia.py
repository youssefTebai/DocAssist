"""Récupération de pages Wikipédia FR (CC BY-SA 4.0) via l'API publique : une page par pathologie.

Licence consignée dans data/SOURCES.md avant la première exécution. Aucune donnée personnelle
n'est envoyée (agent générique, titres de pages publiques).
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://fr.wikipedia.org/w/api.php"
AGENT = "MiniMedAssistCours/0.1 (projet de cours NLP; recuperation de 15 pages)"
RACINE = Path(__file__).resolve().parents[3]
DEFAUT = RACINE / "data" / "raw" / "wikipedia"

# pathologie DDXPlus (nom anglais) -> titre de la page Wikipédia FR
PAGES = {
    "URTI": "Rhinopharyngite",
    "Viral pharyngitis": "Pharyngite",
    "Pulmonary embolism": "Embolie pulmonaire",
    "Influenza": "Grippe",
    "Bronchitis": "Bronchite",
    "Pneumonia": "Pneumonie",
    "Acute otitis media": "Otite moyenne",
    "Acute laryngitis": "Laryngite",
    "Chronic rhinosinusitis": "Sinusite",
    "Acute pulmonary edema": "Œdème aigu du poumon",
    "Bronchiectasis": "Dilatation des bronches",
    "Epiglottitis": "Épiglottite",
    "Bronchospasm / acute asthma exacerbation": "Asthme",
    "Allergic sinusitis": "Rhinite allergique",
    "Acute COPD exacerbation / infection": "Bronchopneumopathie chronique obstructive",
}


def _slug(titre: str) -> str:
    import unicodedata

    base = unicodedata.normalize("NFD", titre.lower())
    base = "".join(c for c in base if unicodedata.category(c) != "Mn").replace("œ", "oe")
    return "".join(c if c.isalnum() else "_" for c in base).strip("_")


def recuperer_page(titre: str) -> dict:
    params = {
        "action": "query", "format": "json", "redirects": 1, "titles": titre,
        "prop": "extracts|revisions", "explaintext": 1, "exsectionformat": "wiki",
        "rvprop": "ids|timestamp",
    }  # fmt: skip
    req = urllib.request.Request(
        f"{API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": AGENT}
    )
    for essai in range(5):  # l'API limite le débit : on attend puis on réessaie
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                page = next(iter(json.load(r)["query"]["pages"].values()))
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or essai == 4:
                raise
            time.sleep(5 * 2**essai)
    if "extract" not in page:
        raise ValueError(f"page Wikipédia introuvable : {titre}")
    rev = page["revisions"][0]
    return {
        "slug": _slug(page["title"]), "titre": page["title"], "revid": rev["revid"],
        "horodatage": rev["timestamp"],
        "url": "https://fr.wikipedia.org/wiki/"
        + urllib.parse.quote(page["title"].replace(" ", "_")),
        "licence": "CC BY-SA 4.0", "texte": page["extract"],
    }  # fmt: skip


def main(dest: Path = DEFAUT) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    index = []
    for pathologie, titre in PAGES.items():
        time.sleep(2)
        d = recuperer_page(titre)
        d["pathologie"] = pathologie
        (dest / f"{d['slug']}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        cles = ("pathologie", "slug", "titre", "revid", "horodatage", "url")
        index.append({k: d[k] for k in cles}
                     | {"mots": len(d["texte"].split())})  # fmt: skip
        print(
            f"{pathologie:45s} <- {d['titre']} (rév. {d['revid']}, {len(d['texte'].split())} mots)"
        )
    (dest / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
