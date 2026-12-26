import urllib.request

import pytest

from minimedassist.data import fetch

ABC_MD5 = "900150983cd24fb0d6963f7d28e17f72"


def test_md5_of_fichier(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    assert fetch.md5_of(f) == ABC_MD5


def test_catalogue_des_fichiers_attendus():
    assert fetch.DDXPLUS_FILES["release_validate_patients.zip"] == (
        18706053,
        "e4db88e9082f18410de6fd0cb7e74d18",
    )
    assert fetch.DDXPLUS_FILES["README.md"] == (7617, "4f4cf9c153bb86157b53a2610bae9e00")


def test_verify_file_accepte_fichier_conforme(tmp_path, monkeypatch):
    monkeypatch.setitem(fetch.DDXPLUS_FILES, "t.bin", (3, ABC_MD5))
    f = tmp_path / "t.bin"
    f.write_bytes(b"abc")
    fetch.verify_file(f, "t.bin")


def test_verify_file_refuse_fichier_altere(tmp_path, monkeypatch):
    monkeypatch.setitem(fetch.DDXPLUS_FILES, "t.bin", (3, ABC_MD5))
    f = tmp_path / "t.bin"
    f.write_bytes(b"abd")
    with pytest.raises(ValueError, match="md5"):
        fetch.verify_file(f, "t.bin")


def test_verify_file_refuse_mauvaise_taille(tmp_path, monkeypatch):
    monkeypatch.setitem(fetch.DDXPLUS_FILES, "t.bin", (3, ABC_MD5))
    f = tmp_path / "t.bin"
    f.write_bytes(b"abcd")
    with pytest.raises(ValueError, match="taille"):
        fetch.verify_file(f, "t.bin")


def test_fetch_sans_reseau_si_fichier_deja_valide(tmp_path, monkeypatch):
    monkeypatch.setitem(fetch.DDXPLUS_FILES, "t.bin", (3, ABC_MD5))
    (tmp_path / "t.bin").write_bytes(b"abc")

    def _pas_de_reseau(*a, **k):
        raise AssertionError("appel réseau interdit")

    monkeypatch.setattr(urllib.request, "urlopen", _pas_de_reseau)
    assert fetch.fetch_ddxplus(tmp_path, ["t.bin"]) == [tmp_path / "t.bin"]


def test_fetch_refuse_un_nom_inconnu(tmp_path):
    with pytest.raises(ValueError, match="inconnu"):
        fetch.fetch_ddxplus(tmp_path, ["autre.zip"])
