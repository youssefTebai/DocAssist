"""Récupération vérifiée des fichiers DDXPlus (figshare, article 20043374).

Les tailles et sommes de contrôle viennent de l'API figshare (lues le 2026-12-15).
Aucun téléchargement ne doit être lancé sans l'accord de l'étudiant (voir CLAUDE.md).
"""

import hashlib
import json
import urllib.request
from pathlib import Path

ARTICLE_API = "https://api.figshare.com/v2/articles/20043374"

DDXPLUS_FILES: dict[str, tuple[int, str]] = {
    "README.md": (7617, "4f4cf9c153bb86157b53a2610bae9e00"),
    "release_evidences.json": (198524, "7a179f8885b2c54677d934b35eaa9ba5"),
    "release_conditions.json": (26793, "8bfa78b9bd3e1f8fba359fd663b0f637"),
    "release_validate_patients.zip": (18706053, "e4db88e9082f18410de6fd0cb7e74d18"),
}


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def verify_file(path: Path, name: str) -> None:
    """Lève ValueError si le fichier n'a pas la taille et le md5 attendus pour `name`."""
    if name not in DDXPLUS_FILES:
        raise ValueError(f"Fichier inconnu : {name}")
    taille, md5 = DDXPLUS_FILES[name]
    if path.stat().st_size != taille:
        raise ValueError(f"La taille de {name} est inattendue (attendu {taille} octets).")
    if md5_of(path) != md5:
        raise ValueError(f"Somme de contrôle md5 incorrecte pour {name}.")


def _est_valide(path: Path, name: str) -> bool:
    if not path.exists():
        return False
    try:
        verify_file(path, name)
    except ValueError:
        return False
    return True


def fetch_ddxplus(dest: Path, names: list[str]) -> list[Path]:
    """Télécharge les fichiers demandés dans `dest` (sauf si déjà valides) et les vérifie."""
    inconnus = [n for n in names if n not in DDXPLUS_FILES]
    if inconnus:
        raise ValueError(f"Fichier inconnu : {', '.join(inconnus)}")
    dest.mkdir(parents=True, exist_ok=True)
    chemins = [dest / n for n in names]
    a_telecharger = [n for n, p in zip(names, chemins) if not _est_valide(p, n)]
    if a_telecharger:
        with urllib.request.urlopen(ARTICLE_API, timeout=60) as r:
            urls = {f["name"]: f["download_url"] for f in json.load(r)["files"]}
        for n in a_telecharger:
            cible = dest / n
            tmp = cible.with_suffix(cible.suffix + ".part")
            with urllib.request.urlopen(urls[n], timeout=300) as r, open(tmp, "wb") as out:
                for bloc in iter(lambda: r.read(1 << 20), b""):
                    out.write(bloc)
            verify_file(tmp, n)
            tmp.replace(cible)
    return chemins
