"""BiLSTM + attention additive (Keras 3), tête à 3 états par evidence.

Architecture (comme le Workshop 5 : une couche d'attention qui pondère les pas de temps) :
Embedding (initialisé par Word2Vec) -> BiLSTM -> attention additive -> Dense -> (40 x 3) logits.
Les poids d'attention sont exposés pour l'explication (`attention_weights`).
"""

import numpy as np

from minimedassist.nlp.embeddings import entrainer_word2vec, tokeniser

PAD, INCONNU = 0, 1
LONGUEUR_MAX = 200


def construire_vocabulaire(textes: list[str], min_count: int = 2) -> dict[str, int]:
    from collections import Counter

    compte = Counter(t for texte in textes for t in tokeniser(texte))
    mots = sorted(m for m, n in compte.items() if n >= min_count)
    return {m: i + 2 for i, m in enumerate(mots)}


def encoder(textes: list[str], vocab: dict[str, int], longueur: int = LONGUEUR_MAX) -> np.ndarray:
    sortie = np.zeros((len(textes), longueur), dtype=np.int32)
    for i, texte in enumerate(textes):
        ids = [vocab.get(t, INCONNU) for t in tokeniser(texte)][:longueur]
        sortie[i, : len(ids)] = ids
    return sortie


def _couche_attention():
    import keras
    from keras import ops

    class AttentionAdditive(keras.layers.Layer):
        """e_t = v . tanh(W h_t) ; alpha = softmax(e) sur les pas non masqués ; c = sum alpha h."""

        def __init__(self, unites: int = 64, **kwargs):
            super().__init__(**kwargs)
            self.unites = unites

        def build(self, forme):
            self.w = self.add_weight(shape=(forme[-1], self.unites), initializer="glorot_uniform")
            self.v = self.add_weight(shape=(self.unites, 1), initializer="glorot_uniform")

        def call(self, h, masque):
            e = ops.squeeze(ops.matmul(ops.tanh(ops.matmul(h, self.w)), self.v), axis=-1)
            e = ops.where(masque, e, -1e9)
            alpha = ops.softmax(e, axis=-1)
            contexte = ops.sum(h * ops.expand_dims(alpha, -1), axis=1)
            return contexte, alpha

        def get_config(self):
            return {**super().get_config(), "unites": self.unites}

    return AttentionAdditive


class BiLSTMAttentionExtractor:
    def __init__(
        self,
        codes: list[str],
        *,
        dim: int = 100,
        unites: int = 64,
        epochs: int = 12,
        patience: int = 3,
        batch: int = 64,
        seed: int = 42,
    ):
        self.codes, self.dim, self.unites = list(codes), dim, unites
        self.epochs, self.patience, self.batch, self.seed = epochs, patience, batch, seed

    def _construire(self, taille_vocab: int, matrice: np.ndarray | None):
        import keras
        from keras import layers, ops

        attention = _couche_attention()
        entree = keras.Input(shape=(LONGUEUR_MAX,), dtype="int32")
        init = keras.initializers.Constant(matrice) if matrice is not None else "uniform"
        # Masque explicite (jetons non nuls) : le LSTM arrière ne part pas du remplissage et
        # l'attention n'attribue aucun poids au remplissage.
        masque = layers.Lambda(lambda t: ops.not_equal(t, 0), output_shape=(LONGUEUR_MAX,))(entree)
        x = layers.Embedding(taille_vocab, self.dim, embeddings_initializer=init)(entree)
        x = layers.Bidirectional(layers.LSTM(self.unites, return_sequences=True))(x, mask=masque)
        x = layers.Dropout(0.2)(x)
        contexte, alpha = attention(self.unites, name="attention")(x, masque)
        x = layers.Dense(128, activation="relu")(contexte)
        x = layers.Dropout(0.2)(x)
        logits = layers.Reshape((len(self.codes), 3))(layers.Dense(len(self.codes) * 3)(x))
        self.modele_ = keras.Model(entree, logits)
        self.modele_attention_ = keras.Model(entree, [logits, alpha])

    def fit(self, textes, etats, textes_val, etats_val):
        import keras

        keras.utils.set_random_seed(self.seed)
        self.vocab_ = construire_vocabulaire(textes)
        w2v = entrainer_word2vec([tokeniser(t) for t in textes], dim=self.dim, seed=self.seed)
        matrice = np.random.default_rng(self.seed).uniform(
            -0.05, 0.05, (len(self.vocab_) + 2, self.dim)
        ).astype("float32")  # fmt: skip
        for mot, i in self.vocab_.items():
            if mot in w2v.wv:
                matrice[i] = w2v.wv[mot]
        matrice[PAD] = 0.0
        self._construire(len(self.vocab_) + 2, matrice)
        self.modele_.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        arret = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=self.patience, restore_best_weights=True
        )
        historique = self.modele_.fit(
            encoder(textes, self.vocab_), etats.astype("int32"),
            validation_data=(encoder(textes_val, self.vocab_), etats_val.astype("int32")),
            epochs=self.epochs, batch_size=self.batch, callbacks=[arret], verbose=2,
        )  # fmt: skip
        self.historique_ = historique.history
        return self

    def predict_proba(self, textes: list[str]) -> np.ndarray:
        import keras

        logits = self.modele_.predict(encoder(textes, self.vocab_), batch_size=256, verbose=0)
        return np.asarray(keras.ops.softmax(logits, axis=-1))

    def predict(self, textes: list[str]) -> np.ndarray:
        return self.predict_proba(textes).argmax(axis=2).astype(np.int8)

    def attention_weights(self, textes: list[str]) -> list[list[tuple[str, float]]]:
        """Pour chaque texte : (jeton, poids d'attention) sur les jetons réels."""
        _, alpha = self.modele_attention_.predict(encoder(textes, self.vocab_), verbose=0)
        sortie = []
        for texte, a in zip(textes, np.asarray(alpha), strict=True):
            jetons = tokeniser(texte)[:LONGUEUR_MAX]
            sortie.append([(t, float(a[i])) for i, t in enumerate(jetons)])
        return sortie

    @classmethod
    def charger(cls, codes: list[str], poids: str, vocab_json: str, **kwargs):
        """Reconstruit l'architecture (vocabulaire sauvegardé) puis recharge les poids."""
        import json

        m = cls(codes, **kwargs)
        m.vocab_ = json.loads(open(vocab_json, encoding="utf-8").read())
        m._construire(len(m.vocab_) + 2, None)
        with np.load(poids) as z:
            m.modele_.set_weights([z[f"w{i}"] for i in range(len(z.files))])
        return m

    def sauver(self, poids: str, vocab_json: str) -> None:
        """Poids en .npz (le format .h5 de Keras 3.16 est incompatible avec numpy 1.x)."""
        import json

        np.savez(poids, **{f"w{i}": w for i, w in enumerate(self.modele_.get_weights())})
        with open(vocab_json, "w", encoding="utf-8") as f:
            json.dump(self.vocab_, f, ensure_ascii=False)
