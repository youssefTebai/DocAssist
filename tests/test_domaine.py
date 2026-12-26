import pytest

from minimedassist.domaine import signes_du_domaine


@pytest.mark.parametrize("texte", [
    "Bonjour",
    "Jeune fille avec des douleurs urinaires, elle boit peu d'eau.",
    "Douleur au genou après une chute de vélo.",
    "Douleur lombaire, sans toux ni dyspnée.",
    "Fièvre et fatigue depuis deux jours.",
    "Douleur du genou, antécédent d'asthme.",
])  # fmt: skip
def test_recit_sans_signe_respiratoire_ou_orl(texte):
    assert signes_du_domaine(texte) == []


@pytest.mark.parametrize("texte", [
    "Toux sèche depuis trois jours.",
    "Il a mal à l'oreille droite.",
    "Elle a du mal à respirer depuis ce matin.",
    "Nez bouché et éternuements.",
    "Ne présente pas de fièvre. Mal de gorge.",
])  # fmt: skip
def test_recit_avec_un_signe_du_domaine(texte):
    assert signes_du_domaine(texte)
