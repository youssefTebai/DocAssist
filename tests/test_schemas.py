import pytest
from pydantic import ValidationError

from minimedassist.schemas import (
    AVERTISSEMENT,
    DifferentialItem,
    ExtractedEvidence,
    MedAssistOutput,
    RedFlag,
    SourceRef,
)


def _source():
    return SourceRef(id="wiki-fr-001", titre="Pneumonie", version="2026-12-01")


def _item(p=0.6, **kw):
    base = dict(
        pathologie="Pneumonie", probabilite=p, arguments_pour=[], arguments_contre=[], sources=[]
    )
    base.update(kw)
    return DifferentialItem(**base)


def _output(**kw):
    base = dict(
        drapeaux_rouges=[],
        evidences_extraites=[],
        differentiel=[_item()],
        questions_utiles=[],
        confiance_globale=0.6,
        abstention=False,
        informations_manquantes=[],
    )
    base.update(kw)
    return MedAssistOutput(**base)


def test_sortie_minimale_valide_avec_avertissement_par_defaut():
    out = _output()
    assert out.avertissement == AVERTISSEMENT


def test_champ_inconnu_refuse():
    with pytest.raises(ValidationError):
        _output(champ_en_trop=1)


@pytest.mark.parametrize("p", [1.2, -0.01])
def test_probabilite_hors_bornes_refusee(p):
    with pytest.raises(ValidationError):
        _item(p)


def test_confiance_hors_bornes_refusee():
    with pytest.raises(ValidationError):
        _output(confiance_globale=-0.1)


def test_texte_vide_refuse():
    with pytest.raises(ValidationError):
        RedFlag(signe="   ", action="orientation urgences", regle="R1")


def test_abstention_sans_informations_manquantes_refusee():
    with pytest.raises(ValidationError):
        _output(abstention=True, informations_manquantes=[])


def test_abstention_avec_informations_manquantes_acceptee():
    out = _output(abstention=True, informations_manquantes=["Fièvre ?"])
    assert out.abstention is True


def test_plus_de_cinq_hypotheses_refuse():
    items = [_item(0.1) for _ in range(6)]
    with pytest.raises(ValidationError):
        _output(differentiel=items)


def test_differentiel_non_trie_refuse():
    with pytest.raises(ValidationError):
        _output(differentiel=[_item(0.2), _item(0.5)])


def test_argument_sans_source_refuse():
    with pytest.raises(ValidationError, match="source"):
        _item(arguments_pour=["Toux productive"], sources=[])


def test_argument_avec_source_accepte():
    item = _item(arguments_pour=["Toux productive"], sources=[_source()])
    assert item.sources[0].id == "wiki-fr-001"


def test_avertissement_modifie_refuse():
    with pytest.raises(ValidationError):
        _output(avertissement="Tout va bien")


def test_etat_evidence_inconnu_refuse():
    with pytest.raises(ValidationError):
        ExtractedEvidence(code="E_91", libelle="Fièvre", etat="peut-etre", extrait=None)
