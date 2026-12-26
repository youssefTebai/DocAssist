import json

import numpy as np
import pandas as pd
import pytest

import m1_baseline
from minimedassist.data import split as split_module
from minimedassist.data.catalog import Evidence
from minimedassist.data.features import freeze_evidences
from minimedassist.data.split import write_frozen

PATHOS = ["A", "B", "C"]


def _jeu_fige(dossier):
    rng = np.random.default_rng(0)
    lignes = []
    for i in range(420):
        split = "train" if i < 300 else ("val" if i < 360 else "test")
        p = i % 3
        codes = {f"E_{p + 1}"}
        if rng.random() < 0.3:
            codes.add(f"E_{rng.integers(1, 4)}")
        lignes.append(
            dict(
                row_id=i, split=split, age=int(rng.integers(1, 90)), sex="FM"[i % 2],
                pathology=PATHOS[p], evidences=sorted(codes), n_nonbinary=0,
            )
        )
    write_frozen(pd.DataFrame(lignes), "md5", dossier)
    catalogue = {
        f"E_{j}": Evidence(f"E_{j}", "fr", "en", False, True) for j in (1, 2, 3)
    }
    freeze_evidences(["E_1", "E_2", "E_3"], catalogue, dossier / "evidences_frozen.json")


@pytest.fixture
def appels(monkeypatch):
    noms = []
    reel = split_module.load_split

    def espion(name, **kw):
        noms.append(name)
        return reel(name, **kw)

    monkeypatch.setattr(m1_baseline, "load_split", espion)
    return noms


def test_run_m1_contenu_et_test_jamais_lu(tmp_path, appels):
    _jeu_fige(tmp_path / "data")
    r = m1_baseline.run_m1(tmp_path / "data", tmp_path / "out")
    assert set(appels) == {"train", "val"}
    assert r["n_patients"] == {"train": 300, "val": 60, "test": 60}
    assert r["pathologies"] == PATHOS
    assert r["n_evidences"] == 3
    for cle in ("top1", "top3", "top5", "ece", "brier"):
        assert cle in r["logreg"] and cle in r["prior"]
    assert set(r["calibration"]) == {
        "ece_before", "ece_after", "brier_before", "brier_after", "temperature",
    }
    assert set(r["accuracy_by_pathology"]) == set(PATHOS)
    assert set(r["accuracy_by_sex"]) == {"F", "M"}
    assert set(r["accuracy_by_age_band"]) <= {"<18", "18-39", "40-64", ">=65"}
    assert r["logreg"]["top1"] > r["prior"]["top1"]
    assert (tmp_path / "out" / "m1_validation.json").exists()
    assert "limites" in (tmp_path / "out" / "m1_validation.md").read_text(encoding="utf-8").lower()


def test_run_m1_reproductible_octet_pour_octet(tmp_path):
    _jeu_fige(tmp_path / "data")
    m1_baseline.run_m1(tmp_path / "data", tmp_path / "o1")
    m1_baseline.run_m1(tmp_path / "data", tmp_path / "o2")
    a = (tmp_path / "o1" / "m1_validation.json").read_bytes()
    b = (tmp_path / "o2" / "m1_validation.json").read_bytes()
    assert a == b
    assert json.loads(a)["seed"] == 42
