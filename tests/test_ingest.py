import json
import zipfile

import pytest

from minimedassist.data import fetch, ingest
from minimedassist.data.split import load_split

SIZES = {"train": 300, "val": 60, "test": 60}


def _evidence(code):
    return {
        "name": code, "question_fr": "q", "question_en": "q", "is_antecedent": False,
        "data_type": "B",
    }


def _raw_dir(tmp_path, monkeypatch, patho_patients=("A", "B", "C"), conditions=("A", "B", "C")):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "release_evidences.json").write_text(
        json.dumps({"E_1": _evidence("E_1"), "E_2": _evidence("E_2")}), encoding="utf-8"
    )
    (raw / "release_conditions.json").write_text(
        json.dumps(
            {f"{c}_fr": {"cond-name-fr": f"{c}_fr", "cond-name-eng": c} for c in conditions}
        ),
        encoding="utf-8",
    )
    lignes = ["AGE,DIFFERENTIAL_DIAGNOSIS,SEX,PATHOLOGY,EVIDENCES,INITIAL_EVIDENCE\n"]
    for i in range(600):
        p = patho_patients[i % len(patho_patients)]
        lignes.append(f'{20 + i % 50},"[]",{"F" if i % 2 else "M"},{p},"[\'E_{i % 2 + 1}\']",E_1\n')
    with zipfile.ZipFile(raw / "release_validate_patients.zip", "w") as z:
        z.writestr("release_validate_patients", "".join(lignes))
    noms = ("release_evidences.json", "release_conditions.json", "release_validate_patients.zip")
    for nom in noms:
        f = raw / nom
        monkeypatch.setitem(fetch.DDXPLUS_FILES, nom, (f.stat().st_size, fetch.md5_of(f)))
    return raw


def test_ingest_ecrit_un_decoupage_fige_et_reproductible(tmp_path, monkeypatch):
    raw = _raw_dir(tmp_path, monkeypatch)
    ingest.ingest(raw, tmp_path / "out1", k=3, sizes=SIZES)
    ingest.ingest(raw, tmp_path / "out2", k=3, sizes=SIZES)
    m1 = (tmp_path / "out1" / "split_manifest.json").read_text(encoding="utf-8")
    m2 = (tmp_path / "out2" / "split_manifest.json").read_text(encoding="utf-8")
    assert m1 == m2
    manifeste = json.loads(m1)
    assert manifeste["source_md5"] == fetch.md5_of(raw / "release_validate_patients.zip")
    assert len(load_split("train", data_dir=tmp_path / "out1")) == 300


def test_ingest_refuse_une_pathologie_hors_catalogue(tmp_path, monkeypatch):
    raw = _raw_dir(tmp_path, monkeypatch, patho_patients=("A", "B", "Z"))
    with pytest.raises(ValueError, match="pathologie"):
        ingest.ingest(raw, tmp_path / "out", k=3, sizes=SIZES)


def test_ingest_refuse_un_fichier_source_altere(tmp_path, monkeypatch):
    raw = _raw_dir(tmp_path, monkeypatch)
    with open(raw / "release_validate_patients.zip", "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="taille|md5"):
        ingest.ingest(raw, tmp_path / "out", k=3, sizes=SIZES)


def test_ingest_pathologies_explicites(tmp_path, monkeypatch):
    raw = _raw_dir(tmp_path, monkeypatch)
    tailles = {"train": 300, "val": 40, "test": 40}
    ingest.ingest(raw, tmp_path / "out", sizes=tailles, pathologies=["A", "B"])
    manifeste = json.loads((tmp_path / "out" / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifeste["pathologies"] == ["A", "B"]
    assert set(load_split("train", data_dir=tmp_path / "out")["pathology"]) == {"A", "B"}


def test_ingest_pathologie_explicite_hors_catalogue_refusee(tmp_path, monkeypatch):
    raw = _raw_dir(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="pathologie"):
        ingest.ingest(raw, tmp_path / "out", sizes=SIZES, pathologies=["A", "Z"])
