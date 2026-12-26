"""Lancement de l'application en une commande (utilisé par Lancer_MiniMedAssist.bat).

    .venv\\Scripts\\python -m minimedassist.lancement   # vérifie puis ouvre l'application
    .venv\\Scripts\\python -m minimedassist.lancement --verifier   # vérifie seulement

Rien n'est téléchargé : un fichier absent est signalé avec la commande qui le produit.
"""

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Callable
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
HOTE = "127.0.0.1"  # jamais accessible depuis le réseau : outil local
PORT = 8501
DELAI_DEMARRAGE = 120  # secondes
MODELE_DE_BASE = "distilbert-base-multilingual-cased"

_DDXPLUS = "voir README, étape 2 (DDXPlus)"
FICHIERS_REQUIS = {
    "app.py": "récupérer le dépôt complet",
    "models/m3/pipeline.joblib": "python eval/m3_pipeline.py",
    "models/m2/bert_s42.pt": "python eval/m2_extraction.py train bert --seed 42",
    "data/raw/ddxplus/release_evidences.json": _DDXPLUS,
    "data/raw/ddxplus/release_conditions.json": _DDXPLUS,
    "data/raw/wikipedia/index.json": "python -m minimedassist.sources.wikipedia",
}


def modele_de_base_en_cache() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return all(
        isinstance(try_to_load_from_cache(MODELE_DE_BASE, nom), str)
        for nom in ("config.json", "model.safetensors", "tokenizer.json")
    )


def verifier(
    racine: Path = RACINE, modele_en_cache: Callable[[], bool] = modele_de_base_en_cache
) -> list[str]:
    """Liste des problèmes qui empêcheraient l'application de démarrer (vide si tout est prêt)."""
    problemes = [
        f"fichier absent : {relatif} -> {commande}"
        for relatif, commande in FICHIERS_REQUIS.items()
        if not (racine / relatif).is_file()
    ]
    if not modele_en_cache():
        problemes.append(
            f"modèle de base {MODELE_DE_BASE} absent du cache Hugging Face (environ 540 Mo) -> "
            f"avec Internet : hf download {MODELE_DE_BASE}"
        )
    return problemes


def port_libre(depart: int = PORT) -> int:
    for port in range(depart, depart + 50):
        with socket.socket() as s:
            try:
                s.bind((HOTE, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"aucun port libre entre {depart} et {depart + 49}")


def commande_streamlit(racine: Path, port: int) -> list[str]:
    return [
        sys.executable, "-m", "streamlit", "run", str(racine / "app.py"),
        "--server.address", HOTE,
        "--server.port", str(port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]  # fmt: skip


def environnement(base: dict[str, str]) -> dict[str, str]:
    return {
        **base,
        "HF_HUB_OFFLINE": "1",  # modèle déjà en cache : aucune requête vers Internet
        "USE_TF": "0",  # DistilBERT tourne sous PyTorch : ne pas charger TensorFlow (lent)
        # Un récit à la fois : le processeur suffit (sorties vérifiées identiques) et la carte
        # graphique (4 Go) reste libre pour le LLM, plus rapide ainsi.
        "CUDA_VISIBLE_DEVICES": "-1",
        # Hors ligne, transformers 4.57 avertit à tort d'un tokeniseur « Mistral » incorrect ;
        # jetons et prédictions vérifiés identiques en ligne et hors ligne.
        "TRANSFORMERS_VERBOSITY": "error",
    }


def _attendre(url: str, processus: subprocess.Popen) -> bool:
    fin = time.monotonic() + DELAI_DEMARRAGE
    while time.monotonic() < fin and processus.poll() is None:
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2):
                return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    return False


def main(argv: list[str] | None = None, racine: Path = RACINE) -> int:
    analyseur = argparse.ArgumentParser(description="Lance l'application Mini-MedAssist")
    analyseur.add_argument("--verifier", action="store_true", help="vérifier sans lancer")
    analyseur.add_argument("--sans-navigateur", action="store_true")
    args = analyseur.parse_args(argv)

    problemes = verifier(racine)
    if problemes:
        print("L'application ne peut pas démarrer :")
        for p in problemes:
            print(f"  - {p}")
        return 1
    print("Vérification : tous les fichiers nécessaires sont présents.")
    if args.verifier:
        return 0

    port = port_libre()
    url = f"http://{HOTE}:{port}"
    processus = subprocess.Popen(
        commande_streamlit(racine, port), cwd=racine, env=environnement(dict(os.environ))
    )
    try:
        if not _attendre(url, processus):
            print("L'application n'a pas démarré : voir le message ci-dessus.")
            return 1
        print(f"\nMini-MedAssist est ouvert : {url}")
        print("Le premier affichage charge les modèles (patientez).")
        print("Pour arrêter : fermez cette fenêtre ou appuyez sur Ctrl+C.\n")
        if not args.sans_navigateur:
            webbrowser.open(url)
        return processus.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        if processus.poll() is None:
            processus.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
