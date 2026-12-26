import json

import pandas as pd
import pytest

from minimedassist.data import split as sp

SIZES = {"train": 300, "val": 60, "test": 60}
COUNTS = {"A": 300, "B": 200, "C": 100}


def _df(counts=None):
    rows, i = [], 0
    for patho, n in (counts or COUNTS).items():
        for _ in range(n):
            rows.append(
                dict(
                    row_id=i, age=20 + i % 50, sex="F" if i % 2 else "M", pathology=patho,
                    evidences=[f"E_{i % 7}", f"E_{i % 5 + 10}"], n_nonbinary=i % 3,
                )
            )
            i += 1
    return pd.DataFrame(rows)


def _ids(sample, nom):
    return set(sample.loc[sample["split"] == nom, "row_id"])


def test_select_top_pathologies_ordre_et_egalites():
    df = _df({"A": 5, "C": 3, "B": 3, "D": 1})
    assert sp.select_top_pathologies(df, k=3) == ["A", "B", "C"]
    assert sp.select_top_pathologies(df, k=2) == ["A", "B"]


def test_tailles_exactes_et_aucun_chevauchement():
    sample = sp.make_sample_and_split(_df(), ["A", "B", "C"], SIZES, seed=42)
    for nom, n in SIZES.items():
        assert len(_ids(sample, nom)) == n
    assert not (_ids(sample, "train") & _ids(sample, "val"))
    assert not (_ids(sample, "train") & _ids(sample, "test"))
    assert not (_ids(sample, "val") & _ids(sample, "test"))


def test_graine_reproductible_et_sensible():
    a = sp.make_sample_and_split(_df(), ["A", "B", "C"], SIZES, seed=42)
    b = sp.make_sample_and_split(_df(), ["A", "B", "C"], SIZES, seed=42)
    c = sp.make_sample_and_split(_df(), ["A", "B", "C"], SIZES, seed=43)
    assert a["row_id"].tolist() == b["row_id"].tolist()
    assert a["split"].tolist() == b["split"].tolist()
    assert _ids(a, "train") != _ids(c, "train")


def test_stratification_a_un_patient_pres():
    sample = sp.make_sample_and_split(_df(), ["A", "B", "C"], SIZES, seed=42)
    part = {"A": 0.5, "B": 1 / 3, "C": 1 / 6}
    for nom, n in SIZES.items():
        compte = sample[sample["split"] == nom]["pathology"].value_counts()
        for patho, p in part.items():
            assert abs(compte[patho] - n * p) <= 1


def test_pas_assez_de_patients_refuse():
    with pytest.raises(ValueError, match="effectif"):
        sp.make_sample_and_split(_df({"A": 100, "B": 100}), ["A", "B"], SIZES, seed=42)


def test_pathologie_trop_rare_refusee():
    with pytest.raises(ValueError, match="pathologie"):
        sp.make_sample_and_split(_df({"A": 500, "B": 2}), ["A", "B"], SIZES, seed=42)


def test_pathologie_absente_refusee():
    with pytest.raises(ValueError, match="pathologie"):
        sp.make_sample_and_split(_df(), ["A", "Z"], SIZES, seed=42)


@pytest.fixture
def frozen(tmp_path):
    sample = sp.make_sample_and_split(_df(), ["A", "B", "C"], SIZES, seed=42)
    sp.write_frozen(sample, source_md5="abc123", out_dir=tmp_path)
    return sample, tmp_path


def test_manifeste(frozen):
    _, d = frozen
    m = json.loads((d / "split_manifest.json").read_text(encoding="utf-8"))
    assert m["seed"] == 42
    assert m["source_md5"] == "abc123"
    assert m["pathologies"] == ["A", "B", "C"]
    assert m["sizes"] == SIZES
    assert set(m["sha256"]) == {"train", "val", "test"}


def test_aller_retour_du_decoupage(frozen):
    sample, d = frozen
    train = sp.load_split("train", data_dir=d)
    attendu = sample[sample["split"] == "train"].sort_values("row_id")
    assert train["row_id"].tolist() == attendu["row_id"].tolist()
    assert train["evidences"].tolist() == attendu["evidences"].tolist()
    assert len(sp.load_split("val", data_dir=d)) == 60


def test_test_verrouille_sans_evaluation_finale(frozen):
    _, d = frozen
    with pytest.raises(PermissionError, match="évaluation finale"):
        sp.load_split("test", data_dir=d)
    assert len(sp.load_split("test", final_evaluation=True, data_dir=d)) == 60


def test_fichier_altere_refuse(frozen):
    _, d = frozen
    csv = d / "patients_sample.csv"
    lignes = csv.read_text(encoding="utf-8").splitlines(keepends=True)
    i = next(k for k, ligne in enumerate(lignes) if ",train," in ligne)
    lignes[i] = lignes[i].replace(",F,", ",X,").replace(",M,", ",X,")  # le sexe devient « X »
    csv.write_text("".join(lignes), encoding="utf-8")
    with pytest.raises(ValueError, match="intégrité"):
        sp.load_split("train", data_dir=d)


def test_nom_de_split_inconnu_refuse(frozen):
    _, d = frozen
    with pytest.raises(ValueError, match="inconnu"):
        sp.load_split("autre", data_dir=d)
