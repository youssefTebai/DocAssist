import pytest

from minimedassist.relecture import accord_brut, divergences, kappa_cohen, lire_feuille


def test_kappa_accord_parfait_et_hasard():
    assert kappa_cohen(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    # accord égal à celui du hasard (2 classes équilibrées indépendantes) -> kappa 0
    assert kappa_cohen(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)


def test_kappa_valeur_connue():
    # 10 o/o, 5 n/n, 3 o/n, 2 n/o : po = 0,75 ; pe = 0,65*0,60 + 0,35*0,40 = 0,53
    # kappa = 0,22 / 0,47
    a = ["o"] * 13 + ["n"] * 7
    b = ["o"] * 10 + ["n"] * 3 + ["o"] * 2 + ["n"] * 5
    assert kappa_cohen(a, b) == pytest.approx(0.22 / 0.47, abs=1e-6)


def test_kappa_une_seule_classe_partagee_vaut_un():
    assert kappa_cohen(["a", "a"], ["a", "a"]) == 1.0


def test_listes_de_longueurs_differentes_refusees():
    with pytest.raises(ValueError, match="même longueur"):
        kappa_cohen(["a"], ["a", "b"])
    with pytest.raises(ValueError, match="même longueur"):
        accord_brut([], [])


def test_accord_brut_et_divergences():
    assert accord_brut(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(2 / 3)
    assert divergences(["i1", "i2", "i3"], ["a", "b", "c"], ["a", "x", "c"]) == [("i2", "b", "x")]


def _ecrire(chemin, lignes):
    chemin.write_text("id;texte;reponse\n" + "\n".join(lignes) + "\n", encoding="utf-8-sig")


def test_lire_feuille_normalise_la_casse_et_les_espaces(tmp_path):
    f = tmp_path / "a.csv"
    _ecrire(f, ["A01;un texte;  Urgence ", "A02;autre;BENIN"])
    assert lire_feuille(f, "id", "reponse", {"urgence", "benin", "ambigu"}) == {
        "A01": "urgence",
        "A02": "benin",
    }


def test_lire_feuille_signale_reponses_manquantes_ou_invalides_sans_citer_le_texte(tmp_path):
    f = tmp_path / "a.csv"
    _ecrire(f, ["A01;texte confidentiel;", "A02;autre;peut-etre", "A03;ok;urgence"])
    with pytest.raises(ValueError) as e:
        lire_feuille(f, "id", "reponse", {"urgence", "benin", "ambigu"})
    msg = str(e.value)
    assert "A01" in msg and "A02" in msg and "A03" not in msg
    assert "texte confidentiel" not in msg
