import numpy as np
import pytest

pytest.importorskip("keras")

from minimedassist.nlp.lstm_attention import (  # noqa: E402
    BiLSTMAttentionExtractor,
    construire_vocabulaire,
    encoder,
)

TEXTES = (
    ["il présente une toux sèche et de la fièvre", "toux persistante et fièvre élevée"] * 20
    + ["pas de toux ni de fièvre", "il n'a pas de fièvre ni de toux"] * 20
    + ["rien à signaler consultation de routine", "patient calme sans plainte"] * 20
)
ETATS = np.array([[1]] * 40 + [[2]] * 40 + [[0]] * 40, dtype=np.int8)


def test_encodage_remplissage_et_inconnus():
    vocab = construire_vocabulaire(TEXTES)
    x = encoder(["toux zzzinconnu"], vocab, longueur=5)
    assert x.shape == (1, 5) and x[0, 0] == vocab["toux"] and x[0, 1] == 1 and x[0, 2:].sum() == 0


def test_bilstm_attention_apprend_et_expose_l_attention():
    m = BiLSTMAttentionExtractor(
        ["E_201"], dim=16, unites=8, epochs=60, patience=60, batch=16, seed=3
    )
    m.fit(TEXTES, ETATS, TEXTES, ETATS)
    pred = m.predict(
        [
            "il présente une toux sèche et de la fièvre",
            "pas de toux ni de fièvre",
            "patient calme sans plainte",
        ]
    ).ravel()
    assert pred.tolist() == [1, 2, 0]
    poids = m.attention_weights(["pas de toux"])[0]
    assert [t for t, _ in poids] == ["pas", "de", "toux"]
    assert abs(sum(p for _, p in poids) - 1.0) < 1e-4


def test_sauvegarde_et_rechargement_des_poids(tmp_path):
    m = BiLSTMAttentionExtractor(
        ["E_201"], dim=16, unites=8, epochs=2, patience=2, batch=16, seed=3
    )
    m.fit(TEXTES, ETATS, TEXTES, ETATS)
    m.sauver(str(tmp_path / "w.npz"), str(tmp_path / "vocab.json"))
    m2 = BiLSTMAttentionExtractor.charger(
        ["E_201"], str(tmp_path / "w.npz"), str(tmp_path / "vocab.json"), dim=16, unites=8
    )
    assert np.allclose(m.predict_proba(TEXTES[:5]), m2.predict_proba(TEXTES[:5]), atol=1e-5)
