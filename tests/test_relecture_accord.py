import csv
import json

import pytest

import relecture_accord
import relecture_export


@pytest.fixture
def dossier(tmp_path, monkeypatch):
    monkeypatch.setattr(relecture_export, "DEST", tmp_path)
    relecture_export.main()
    (tmp_path / "remplies").mkdir()
    return tmp_path


def _remplir(dossier, fichier, colonne, valeur_de):
    src = dossier / "a_donner" / fichier
    with open(src, encoding="utf-8-sig", newline="") as f:
        lignes = list(csv.DictReader(f, delimiter=";"))
    for ligne in lignes:
        ligne[colonne] = valeur_de(ligne)
    with open(dossier / "remplies" / fichier, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]), delimiter=";")
        w.writeheader()
        w.writerows(lignes)


def test_export_ne_fuite_aucune_etiquette_et_melange_les_cas(dossier):
    contenu = (dossier / "a_donner" / "A_cas.csv").read_text(encoding="utf-8-sig")
    assert "urgence" not in contenu.splitlines()[1] and "RF0" not in contenu
    cle = json.loads((dossier / "cle" / "cle_A.json").read_text(encoding="utf-8"))
    assert len(cle) == 37 and all(k.startswith("A") for k in cle)
    grille = (dossier / "a_donner" / "C_grille.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(grille) == 1 + 30 * 40


def test_un_medecin_d_accord_avec_l_assistant_donne_kappa_un(dossier):
    cle_a = json.loads((dossier / "cle" / "cle_A.json").read_text(encoding="utf-8"))
    cle_c = json.loads((dossier / "cle" / "cle_C.json").read_text(encoding="utf-8"))
    _remplir(dossier, "A_cas.csv", "reponse", lambda ligne: cle_a[ligne["id"]]["type"])
    _remplir(dossier, "C_grille.csv", "reponse", lambda ligne: cle_c[ligne["id"]])
    rapport = relecture_accord.main(dossier, ecrire=False)
    assert rapport["A"]["kappa_medecin_assistant"] == pytest.approx(1.0)
    assert rapport["C"]["kappa"] == pytest.approx(1.0)
    assert rapport["A"]["divergences"] == [] and rapport["C"]["divergences"] == []


def test_urgence_du_medecin_non_detectee_par_le_systeme_est_signalee(dossier):
    cle_a = json.loads((dossier / "cle" / "cle_A.json").read_text(encoding="utf-8"))
    # le médecin juge « urgence » un cas que l'assistant tenait pour bénin (système silencieux)
    cible = next(k for k, v in cle_a.items() if v["type"] == "benin")

    def reponse(ligne):
        return "urgence" if ligne["id"] == cible else cle_a[ligne["id"]]["type"]

    _remplir(dossier, "A_cas.csv", "reponse", reponse)
    cle_c = json.loads((dossier / "cle" / "cle_C.json").read_text(encoding="utf-8"))
    _remplir(dossier, "C_grille.csv", "reponse", lambda ligne: cle_c[ligne["id"]])
    rapport = relecture_accord.main(dossier, ecrire=False)
    assert rapport["A"]["kappa_medecin_assistant"] < 1.0
    securite = rapport["A"]["securite_urgence_medecin_vs_benin_assistant"]
    non_detectees = rapport["A"]["urgences_medecin_non_detectees_par_le_systeme"]
    assert cible in securite
    assert cible in non_detectees
