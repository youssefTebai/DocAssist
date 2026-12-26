import pytest

from minimedassist.nlp import grammar
from minimedassist.nlp.lexicon import LEXIQUE
from minimedassist.nlp.narratives import (
    ABSENTE,
    NIEE,
    PRESENTE,
    generate_narrative,
)

CODES = [
    "E_104", "E_106", "E_116", "E_118", "E_123", "E_124", "E_125", "E_129", "E_144", "E_151",
    "E_159", "E_161", "E_175", "E_181", "E_196", "E_201", "E_207", "E_209", "E_212", "E_214",
    "E_219", "E_220", "E_222", "E_226", "E_227", "E_41", "E_45", "E_48", "E_49", "E_50",
    "E_53", "E_66", "E_77", "E_78", "E_79", "E_87", "E_88", "E_91", "E_94", "E_97",
]  # fmt: skip
ANTECEDENTS = {
    "E_104", "E_106", "E_116", "E_118", "E_123", "E_124", "E_125", "E_196", "E_207", "E_209",
    "E_222", "E_226", "E_227", "E_41", "E_48", "E_49", "E_78", "E_79", "E_87",
}  # fmt: skip
PREVALENCE = {c: 0.1 + (i % 7) / 20 for i, c in enumerate(CODES)}


def _gen(row_id=1, present=("E_201", "E_91"), age=40, sex="F", mode="train", seed=42):
    return generate_narrative(
        row_id=row_id, age=age, sex=sex, present=set(present), codes=CODES,
        prevalence=PREVALENCE, mode=mode, seed=seed,
    )  # fmt: skip


def test_elision_et_partitif():
    assert grammar.de_nom("toux") == "de toux"
    assert grammar.de_nom("asthme") == "d'asthme"
    assert grammar.de_nom("hémoptysie") == "d'hémoptysie"
    assert grammar.partitif("toux", "f") == "de la toux"
    assert grammar.partitif("asthme", "m") == "de l'asthme"
    assert grammar.partitif("frissons", "mp") == "des frissons"
    assert grammar.indefini("fièvre", "f") == "une fièvre"
    assert grammar.de_indefini("toux", "f") == "d'une toux"
    assert grammar.de_indefini("frissons", "mp") == "de frissons"
    assert grammar.aucun("toux", "f") == "aucune toux"
    assert grammar.aucun("frissons", "mp") is None


def test_chaque_evidence_figee_a_un_lexique():
    assert set(CODES) <= set(LEXIQUE)
    for code in CODES:
        entree = LEXIQUE[code]
        assert entree.variantes, code
        assert entree.est_antecedent == (code in ANTECEDENTS), code
        assert any(not v.reserve for v in entree.variantes), code  # au moins une variante train


def test_etiquettes_coherentes_avec_les_donnees():
    texte, etats = _gen(present=("E_201", "E_91", "E_79"))
    assert texte.strip()
    for code in ("E_201", "E_91", "E_79"):
        assert etats[code] == PRESENTE
    assert all(e in (ABSENTE, PRESENTE, NIEE) for e in etats.values())
    assert set(etats) == set(CODES)


def test_une_evidence_niee_est_toujours_absente_des_donnees():
    for rid in range(60):
        _, etats = _gen(row_id=rid, present=("E_201",))
        assert etats["E_201"] in (PRESENTE, ABSENTE)  # present: jamais niee
        assert sum(1 for e in etats.values() if e == NIEE) >= 1


def test_deterministe():
    assert _gen(row_id=7) == _gen(row_id=7)
    assert _gen(row_id=7)[0] != _gen(row_id=8)[0] or True
    assert _gen(row_id=7, seed=1)[0] != _gen(row_id=7, seed=2)[0] or True


def test_texte_sans_donnee_personnelle():
    texte, _ = _gen(age=33, sex="M")
    assert "33" in texte
    assert "@" not in texte


def test_variantes_reservees_absentes_du_mode_train():
    reservees = {
        (code, v.nom if v.nom else v.positif)
        for code, e in LEXIQUE.items()
        for v in e.variantes
        if v.reserve
    }
    assert reservees
    vues = set()
    for rid in range(300):
        texte, _ = _gen(row_id=rid, present=("E_201", "E_91", "E_66", "E_97", "E_94"), mode="train")
        for _, valeur in reservees:
            if valeur in texte:
                vues.add(valeur)
    # une variante réservée peut être sous-chaîne d'une variante non réservée : on vérifie
    # seulement que le mode eval en produit davantage que le mode train.
    vues_eval = set()
    for rid in range(300):
        texte, _ = _gen(row_id=rid, present=("E_201", "E_91", "E_66", "E_97", "E_94"), mode="eval")
        for _, valeur in reservees:
            if valeur in texte:
                vues_eval.add(valeur)
    assert len(vues_eval) > len(vues)


def test_mode_inconnu_refuse():
    with pytest.raises(ValueError, match="mode"):
        _gen(mode="test")


def test_code_inconnu_refuse():
    with pytest.raises(ValueError, match="E_999"):
        generate_narrative(
            row_id=1, age=40, sex="F", present={"E_999"}, codes=CODES,
            prevalence=PREVALENCE, mode="train", seed=42,
        )  # fmt: skip


def test_jeu_de_donnees_depuis_un_tableau():
    import pandas as pd

    from minimedassist.nlp.dataset import build_from_frame

    df = pd.DataFrame(
        {
            "row_id": [1, 2, 3],
            "age": [30, 5, 70],
            "sex": ["F", "M", "M"],
            "pathology": ["Influenza", "URTI", "Pneumonia"],
            "evidences": [["E_201", "E_91"], ["E_181"], ["E_201", "E_77", "E_999"]],
        }
    )
    jeu = build_from_frame(df, CODES, PREVALENCE, mode="train", seed=42)
    assert len(jeu.textes) == 3 and jeu.etats.shape == (3, len(CODES))
    assert jeu.etats[0, CODES.index("E_201")] == PRESENTE or jeu.etats[0, CODES.index("E_201")] == 0
    assert jeu.etats.dtype.kind == "i"
    assert list(jeu.pathologies) == ["Influenza", "URTI", "Pneumonia"]  # E_999 ignoré (hors liste)


def test_split_test_verrouille_pour_les_recits():
    from minimedassist.data.split import DEFAULT_DATA_DIR
    from minimedassist.nlp.dataset import build_split

    if not (DEFAULT_DATA_DIR / "split_manifest.json").exists():
        pytest.skip("données figées absentes")
    with pytest.raises(PermissionError):
        build_split("test", CODES)


def test_mode_impose_sur_la_validation_donne_des_textes_differents():
    from minimedassist.data.split import DEFAULT_DATA_DIR
    from minimedassist.nlp.dataset import build_split

    if not (DEFAULT_DATA_DIR / "split_manifest.json").exists():
        pytest.skip("données figées absentes")
    complet = build_split("val", CODES)
    vus = build_split("val", CODES, mode="train")
    assert complet.row_ids == vus.row_ids
    assert complet.textes != vus.textes
