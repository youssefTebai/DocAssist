import socket
from pathlib import Path

from minimedassist import lancement


def _projet_complet(racine: Path) -> None:
    for relatif in lancement.FICHIERS_REQUIS:
        fichier = racine / relatif
        fichier.parent.mkdir(parents=True, exist_ok=True)
        fichier.write_text("x", encoding="utf-8")


def test_projet_complet_sans_probleme(tmp_path):
    _projet_complet(tmp_path)
    assert lancement.verifier(tmp_path, modele_en_cache=lambda: True) == []


def test_chaque_fichier_manquant_est_nomme_avec_sa_commande(tmp_path):
    problemes = lancement.verifier(tmp_path, modele_en_cache=lambda: True)
    assert len(problemes) == len(lancement.FICHIERS_REQUIS)
    for relatif, commande in lancement.FICHIERS_REQUIS.items():
        assert any(relatif in p and commande in p for p in problemes), relatif


def test_modele_de_base_absent_du_cache_est_signale(tmp_path):
    _projet_complet(tmp_path)
    problemes = lancement.verifier(tmp_path, modele_en_cache=lambda: False)
    assert len(problemes) == 1
    assert "distilbert-base-multilingual-cased" in problemes[0]


def test_port_occupe_on_prend_le_suivant():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        occupe = s.getsockname()[1]
        assert lancement.port_libre(occupe) > occupe


def test_application_accessible_seulement_depuis_ce_pc(tmp_path):
    commande = lancement.commande_streamlit(tmp_path, 8501)
    assert commande[commande.index("--server.address") + 1] == "127.0.0.1"
    assert commande[commande.index("--server.port") + 1] == "8501"
    assert commande[commande.index("--browser.gatherUsageStats") + 1] == "false"


def test_echec_de_verification_renvoie_un_code_erreur(tmp_path, capsys):
    assert lancement.main(["--verifier"], racine=tmp_path) == 1
    assert "models/m3/pipeline.joblib" in capsys.readouterr().out


def test_environnement_hors_ligne_et_sans_tensorflow():
    env = lancement.environnement({"PATH": "x", "USE_TF": "1"})
    assert env["PATH"] == "x"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["USE_TF"] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"  # carte graphique laissée au LLM
