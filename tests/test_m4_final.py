import pytest

import m4_final


def test_l_evaluation_finale_ne_tourne_qu_une_fois(tmp_path, monkeypatch):
    rapport = tmp_path / "m4_test_final.json"
    rapport.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(m4_final, "SORTIE_JSON", rapport)
    with pytest.raises(SystemExit, match="déjà réalisée"):
        m4_final.main()
