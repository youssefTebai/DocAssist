import zipfile

import pytest

from minimedassist.data.catalog import Evidence
from minimedassist.data.patients import parse_evidences, read_patients_zip


def _ev(code, binary=True):
    return Evidence(code=code, libelle_fr="x", libelle_en="x", is_antecedent=False, binary=binary)


CAT = {"E_91": _ev("E_91"), "E_53": _ev("E_53"), "E_55": _ev("E_55", binary=False)}


def test_parse_ecarte_les_non_binaires_et_les_doublons():
    assert parse_evidences("['E_91', 'E_55_@_V_12', 'E_91']", CAT) == (["E_91"], 1)


def test_parse_trie_les_codes():
    assert parse_evidences("['E_91', 'E_53']", CAT) == (["E_53", "E_91"], 0)


def test_parse_compte_chaque_valeur_non_binaire():
    assert parse_evidences("['E_55_@_V_1', 'E_55_@_V_2']", CAT) == ([], 2)


def test_chaine_mal_formee_refusee_sans_reproduire_la_ligne():
    with pytest.raises(ValueError) as exc:
        parse_evidences("E_91 secret-patient", CAT)
    assert "secret-patient" not in str(exc.value)
    assert "mal formé" in str(exc.value)


@pytest.mark.parametrize("raw", ["['E_91'", "[1, 2]", "{'E_91': 1}", float("nan")])
def test_autres_formes_invalides_refusees(raw):
    with pytest.raises(ValueError, match="mal formé"):
        parse_evidences(raw, CAT)


def test_code_inconnu_refuse():
    with pytest.raises(ValueError, match="E_999"):
        parse_evidences("['E_999']", CAT)


def test_evidence_binaire_avec_valeur_refusee():
    with pytest.raises(ValueError, match="E_91"):
        parse_evidences("['E_91_@_V_1']", CAT)


def _zip_patients(tmp_path, lignes):
    entete = "AGE,DIFFERENTIAL_DIAGNOSIS,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE\n"
    p = tmp_path / "p.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("release_validate_patients", entete + "".join(lignes))
    return p


def test_read_patients_zip(tmp_path):
    lignes = [
        '55,"[[\'Anemia\', 0.5]]",F,Anemia,"[\'E_91\', \'E_55_@_V_12\']",E_91\n',
        '30,"[[\'Flu\', 0.9]]",M,Flu,"[\'E_53\']",E_53\n',
    ]
    df = read_patients_zip(_zip_patients(tmp_path, lignes), CAT)
    assert list(df.columns) == ["row_id", "age", "sex", "pathology", "evidences", "n_nonbinary"]
    assert df["row_id"].tolist() == [0, 1]
    assert df["age"].tolist() == [55, 30]
    assert df["sex"].tolist() == ["F", "M"]
    assert df["pathology"].tolist() == ["Anemia", "Flu"]
    assert df["evidences"].tolist() == [["E_91"], ["E_53"]]
    assert df["n_nonbinary"].tolist() == [1, 0]


def test_read_patients_zip_signale_la_ligne_fautive(tmp_path):
    lignes = ['55,"[[]]",F,Anemia,"[\'E_999\']",E_91\n']
    with pytest.raises(ValueError, match="ligne 0"):
        read_patients_zip(_zip_patients(tmp_path, lignes), CAT)
