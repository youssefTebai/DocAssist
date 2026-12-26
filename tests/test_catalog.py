import json

import pytest

from minimedassist.data.catalog import Condition, Evidence, load_conditions, load_evidences

EVIDENCES = {
    "E_91": {
        "name": "E_91", "code_question": "E_91", "question_fr": "Avez-vous de la fièvre?",
        "question_en": "Do you have a fever?", "is_antecedent": False, "default_value": 0,
        "value_meaning": {}, "possible-values": [], "data_type": "B",
    },
    "E_53": {
        "name": "E_53", "code_question": "E_53", "question_fr": "Fumez-vous?",
        "question_en": "Do you smoke?", "is_antecedent": True, "default_value": 0,
        "value_meaning": {}, "possible-values": [], "data_type": "B",
    },
    "E_55": {
        "name": "E_55", "code_question": "E_55", "question_fr": "Où avez-vous mal?",
        "question_en": "Where is the pain?", "is_antecedent": False, "default_value": "NA",
        "value_meaning": {"V_1": {"fr": "tête", "en": "head"}},
        "possible-values": ["V_1"], "data_type": "C",
    },
}

CONDITIONS = {
    "Pneumothorax spontané": {
        "condition_name": "Pneumothorax spontané", "cond-name-fr": "Pneumothorax spontané",
        "cond-name-eng": "Spontaneous pneumothorax", "icd10-id": "J93",
        "symptoms": {}, "antecedents": {},
    },
    "Anémie": {
        "condition_name": "Anémie", "cond-name-fr": "Anémie", "cond-name-eng": "Anemia",
        "icd10-id": "D64", "symptoms": {}, "antecedents": {},
    },
}


def _write(tmp_path, nom, contenu):
    p = tmp_path / nom
    p.write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")
    return p


def test_load_evidences_lit_les_champs(tmp_path):
    cat = load_evidences(_write(tmp_path, "ev.json", EVIDENCES))
    assert set(cat) == {"E_91", "E_53", "E_55"}
    assert cat["E_91"] == Evidence(
        code="E_91", libelle_fr="Avez-vous de la fièvre?", libelle_en="Do you have a fever?",
        is_antecedent=False, binary=True,
    )
    assert cat["E_53"].is_antecedent is True
    assert cat["E_55"].binary is False


def test_load_conditions_cle_anglaise(tmp_path):
    cond = load_conditions(_write(tmp_path, "co.json", CONDITIONS))
    assert set(cond) == {"Spontaneous pneumothorax", "Anemia"}
    assert cond["Anemia"] == Condition(name="Anemia", name_fr="Anémie")


def test_structure_inattendue_refusee(tmp_path):
    with pytest.raises(ValueError, match="structure"):
        load_evidences(_write(tmp_path, "ev.json", [1, 2, 3]))
    sans_type = {"E_1": {k: v for k, v in EVIDENCES["E_91"].items() if k != "data_type"}}
    with pytest.raises(ValueError, match="E_1"):
        load_evidences(_write(tmp_path, "ev2.json", sans_type))
    with pytest.raises(ValueError, match="structure"):
        load_conditions(_write(tmp_path, "co.json", ["x"]))


def test_noms_anglais_dupliques_refuses(tmp_path):
    double = {
        "A": {"cond-name-fr": "A", "cond-name-eng": "Same"},
        "B": {"cond-name-fr": "B", "cond-name-eng": "Same"},
    }
    with pytest.raises(ValueError, match="Same"):
        load_conditions(_write(tmp_path, "co.json", double))
