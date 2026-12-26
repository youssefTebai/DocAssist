import json

import numpy as np
import pandas as pd
import pytest

from minimedassist.data.catalog import Evidence
from minimedassist.data.features import (
    build_features,
    freeze_evidences,
    load_frozen_evidences,
    select_evidences,
)


def _ev(code, binary=True, antecedent=False):
    return Evidence(
        code=code, libelle_fr=f"fr {code}", libelle_en=f"en {code}",
        is_antecedent=antecedent, binary=binary,
    )


CAT = {
    "E_1": _ev("E_1"),
    "E_2": _ev("E_2"),
    "E_3": _ev("E_3", binary=False),
    "E_4": _ev("E_4", antecedent=True),
}


def _train(n_e1, n_e2, n_e3=0, n_e4=0, total=400):
    rows = []
    for i in range(total):
        codes = []
        if i < n_e1:
            codes.append("E_1")
        if i < n_e2:
            codes.append("E_2")
        if i < n_e3:
            codes.append("E_3")
        if i < n_e4:
            codes.append("E_4")
        rows.append(dict(age=30, sex="F", evidences=codes))
    return pd.DataFrame(rows)


def test_support_exact_retenu_et_juste_en_dessous_ecarte():
    train = _train(n_e1=200, n_e2=199)
    assert select_evidences(train, CAT, min_support=200) == ["E_1"]


def test_evidence_non_binaire_jamais_retenue():
    train = _train(n_e1=0, n_e2=0, n_e3=300)
    assert select_evidences(train, CAT, min_support=200) == []


def test_codes_tries():
    train = _train(n_e1=250, n_e2=250, n_e4=250)
    assert select_evidences(train, CAT, min_support=200) == ["E_1", "E_2", "E_4"]


def test_code_hors_catalogue_refuse():
    train = pd.DataFrame([dict(age=30, sex="F", evidences=["E_999"])])
    with pytest.raises(ValueError, match="E_999"):
        select_evidences(train, CAT, min_support=1)


def test_build_features_forme_et_valeurs():
    df = pd.DataFrame(
        [
            dict(age=50, sex="M", evidences=["E_2"]),
            dict(age=10, sex="F", evidences=["E_1", "E_2"]),
        ]
    )
    x = build_features(df, ["E_1", "E_2"])
    assert x.dtype == np.float32
    assert x.shape == (2, 4)
    np.testing.assert_allclose(x[0], [0, 1, 0.5, 1.0])
    np.testing.assert_allclose(x[1], [1, 1, 0.1, 0.0])


def test_build_features_sexe_inconnu_refuse():
    df = pd.DataFrame([dict(age=50, sex="X", evidences=[])])
    with pytest.raises(ValueError, match="sexe"):
        build_features(df, ["E_1"])


def test_gel_et_relecture(tmp_path):
    chemin = tmp_path / "evidences_frozen.json"
    freeze_evidences(["E_1", "E_4"], CAT, chemin)
    assert load_frozen_evidences(chemin) == ["E_1", "E_4"]
    contenu = json.loads(chemin.read_text(encoding="utf-8"))
    assert contenu[1] == {
        "code": "E_4", "libelle_fr": "fr E_4", "libelle_en": "en E_4", "is_antecedent": True,
    }


@pytest.mark.parametrize("code", ["E_999", "E_3"])
def test_gel_refuse_code_inconnu_ou_non_binaire(tmp_path, code):
    with pytest.raises(ValueError, match=code):
        freeze_evidences(["E_1", code], CAT, tmp_path / "f.json")


def test_propose_evidences_lit_uniquement_le_train(tmp_path):
    from minimedassist.data.features import propose_evidences
    from minimedassist.data.split import write_frozen

    lignes = []
    for i in range(400):
        split = "train" if i < 300 else ("val" if i < 350 else "test")
        codes = ["E_1"] + (["E_2"] if i < 10 or i >= 300 else [])
        lignes.append(dict(row_id=i, split=split, age=30, sex="F", pathology="A",
                           evidences=codes, n_nonbinary=0))
    write_frozen(pd.DataFrame(lignes), "md5", tmp_path)
    catalogue = {c: {"name": c, "question_fr": "q", "question_en": "q",
                     "is_antecedent": False, "data_type": "B"} for c in ("E_1", "E_2")}
    (tmp_path / "ev.json").write_text(json.dumps(catalogue), encoding="utf-8")
    # E_2 : 10 patients en train, mais 100 en val/test -> écartée si seul le train compte.
    assert propose_evidences(tmp_path, tmp_path / "ev.json", min_support=200) == ["E_1"]


def test_top_n_garde_les_plus_frequentes():
    train = _train(n_e1=300, n_e2=250, n_e4=220)
    assert select_evidences(train, CAT, min_support=200, top_n=2) == ["E_1", "E_2"]
    assert select_evidences(train, CAT, min_support=200, top_n=None) == ["E_1", "E_2", "E_4"]
