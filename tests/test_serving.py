import pytest

from minimedassist.serving import RACINE, charger_extracteur, charger_pipeline


def test_extracteur_inconnu_refuse():
    with pytest.raises(ValueError, match="extracteur inconnu"):
        charger_extracteur("magie", ["E_201"])


def test_pipeline_absent_donne_un_message_clair(tmp_path):
    with pytest.raises(FileNotFoundError, match="pipeline non entraîné"):
        charger_pipeline(tmp_path)


def test_pipeline_deploye_repond_a_un_recit_reel():
    if not (RACINE / "models" / "m3" / "pipeline.joblib").exists():
        pytest.skip("pipeline non entraîné")
    pipe = charger_pipeline()
    sortie = pipe.analyser(
        "Femme de 24 ans, mal de gorge intense avec fièvre à 38,5. Pas de toux.", 24, "F"
    )
    assert 0.0 <= sortie.confiance_globale <= 1.0
    assert sortie.avertissement
    assert all(s.version for d in sortie.differentiel for s in d.sources)
