import pytest

from minimedassist.redflags import REGLES, detecter


def _ids(texte):
    return {f.regle for f in detecter(texte)}


def test_chaque_regle_a_un_identifiant_une_action_et_un_signe():
    assert len(REGLES) >= 10
    assert len({r.id for r in REGLES}) == len(REGLES)
    assert all(r.signe and r.action for r in REGLES)


def test_detresse_respiratoire():
    assert "RF01_DETRESSE_RESPIRATOIRE" in _ids("Patient cyanosé, tirage intercostal, saturation à 85 %.")


def test_saturation_normale_ne_declenche_pas():
    assert "RF01_DETRESSE_RESPIRATOIRE" not in _ids("Saturation à 97 % en air ambiant.")


def test_negation_empeche_l_alerte():
    assert detecter("Pas d'hémoptysie, pas de détresse respiratoire, apyrétique.") == []


def test_negation_coordonnee_ni():
    assert detecter("Il ne présente ni cyanose ni tirage.") == []


def test_embolie_suspecte_exige_deux_elements():
    assert "RF03_EMBOLIE_SUSPECTE" in _ids("Essoufflement brutal après un vol de dix heures, jambe gonflée.")
    assert "RF03_EMBOLIE_SUSPECTE" not in _ids("Essoufflement à l'effort depuis des mois.")


def test_epiglottite():
    texte = "Fièvre élevée, bave, impossibilité d'avaler, voix étouffée."
    assert "RF04_EPIGLOTTITE" in _ids(texte)


def test_nourrisson_fievre():
    assert "RF09_NOURRISSON_FEBRILE" in _ids("Nourrisson de 5 semaines, fièvre à 38,5.")
    assert "RF09_NOURRISSON_FEBRILE" not in _ids("Nourrisson de 8 mois, fièvre à 38,5.")


def test_nourrisson_fievre_borne_a_moins_de_3_mois():
    # Écart relevé à la préparation de la relecture : le nombre n'était pas borné.
    assert "RF09_NOURRISSON_FEBRILE" not in _ids("Nourrisson de 20 semaines, fièvre à 38,5.")
    assert "RF09_NOURRISSON_FEBRILE" not in _ids("Nourrisson de 100 jours, fièvre à 38,5.")
    assert "RF09_NOURRISSON_FEBRILE" not in _ids("Nourrisson de 3 mois, fièvre à 38,5.")
    for age in ("12 semaines", "20 jours", "90 jours", "2 mois", "1 mois"):
        assert "RF09_NOURRISSON_FEBRILE" in _ids(f"Nourrisson de {age}, fièvre à 38,5."), age


def test_stridor_seul_declenche():
    assert "RF05_STRIDOR" in _ids("Enfant avec un stridor au repos.")


def test_toux_aboyante_seule_sans_gene_ne_declenche_pas():
    # Écart relevé : l'intitulé exige une gêne respiratoire, la règle ne la demandait pas.
    assert "RF05_STRIDOR" not in _ids("Toux aboyante la nuit, l'enfant joue normalement.")
    assert "RF05_STRIDOR" not in _ids("Toux aboyante sans gêne respiratoire.")


def test_toux_aboyante_avec_gene_respiratoire_declenche_une_seule_alerte():
    flags = [f for f in detecter("Toux aboyante avec gêne respiratoire.") if f.regle == "RF05_STRIDOR"]
    assert len(flags) == 1
    flags = [f for f in detecter("Toux aboyante, stridor et gêne respiratoire.") if f.regle == "RF05_STRIDOR"]
    assert len(flags) == 1


def test_mention_ambigue_declenche_une_alerte_prudente():
    flags = detecter("Pas sûr qu'il y ait eu du sang dans les crachats, à vérifier.")
    assert any(f.regle == "RF02_HEMOPTYSIE" and "ambig" in f.signe for f in flags)


def test_aucune_alerte_sur_un_rhume_banal():
    assert detecter("Nez bouché, mal de gorge léger, apyrétique, bon état général.") == []


def test_texte_vide_ou_sans_motif():
    assert detecter("") == []
    assert detecter("Consultation de routine.") == []


def test_alerte_citee_dans_le_texte():
    flags = detecter("Elle crache du sang depuis ce matin.")
    assert flags and "sang" in flags[0].signe.lower()


def test_embolie_apres_operation_recente_avec_complement():
    texte = "Essoufflement brutal et douleur thoracique, opérée de la hanche il y a deux semaines."
    assert "RF03_EMBOLIE_SUSPECTE" in _ids(texte)


@pytest.mark.parametrize("texte", [
    # Cas réel du 24/12/2026 : embolie proposée à 100 % mais aucun drapeau rouge.
    "Douleur brutale à l'inspiration et essoufflement depuis ce matin. Opérée du genou le mois dernier.",
    "Dyspnée, point de côté à l'inspiration, chirurgie récente de la hanche.",
    "Il a mal quand il inspire et il est essoufflé ; opéré récemment.",
    "Gêne respiratoire et douleur quand elle respire, intervention chirurgicale il y a dix jours.",
    "Essoufflée, douleur à l'inspiration profonde, mollet gonflé.",
])  # fmt: skip
def test_embolie_douleur_inspiratoire_essoufflement_et_facteur_de_risque(texte):
    assert [f.regle for f in detecter(texte)].count("RF03_EMBOLIE_SUSPECTE") == 1


@pytest.mark.parametrize("texte", [
    "Douleur à l'inspiration et essoufflement, toux grasse et fièvre.",  # pas de facteur de risque
    "Douleur à l'inspiration, opérée du genou le mois dernier.",  # pas d'essoufflement
    "Essoufflement à l'effort, opérée du genou le mois dernier.",  # pas de douleur
    "Douleur au genou et gêne respiratoire, opérée du genou le mois dernier.",
    "Elle a du mal à respirer, opérée du genou le mois dernier.",
    "Essoufflement et douleur à l'inspiration, opérée du genou il y a dix ans.",
    "Essoufflement, pas de douleur à l'inspiration. Opérée du genou le mois dernier.",
    "Douleur à l'inspiration sans essoufflement. Opérée du genou le mois dernier.",
    "Douleur à l'inspiration et essoufflement. Aucune chirurgie récente.",
])  # fmt: skip
def test_embolie_combinaison_incomplete_ou_niee_ne_declenche_pas(texte):
    assert "RF03_EMBOLIE_SUSPECTE" not in _ids(texte)
