"""DistilBERT multilingue fine-tuné (PyTorch) : tête linéaire (40 x 3) sur le jeton [CLS]."""

import numpy as np

NOM_MODELE = "distilbert-base-multilingual-cased"
LONGUEUR_MAX = 256


class BertExtractor:
    def __init__(
        self,
        codes: list[str],
        *,
        epochs: int = 3,
        batch: int = 16,
        lr: float = 5e-5,
        seed: int = 42,
        nom_modele: str = NOM_MODELE,
    ):
        self.codes, self.epochs, self.batch = list(codes), epochs, batch
        self.lr, self.seed, self.nom_modele = lr, seed, nom_modele

    def _construire(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.peripherique_ = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokeniseur_ = AutoTokenizer.from_pretrained(self.nom_modele)
        base = AutoModel.from_pretrained(self.nom_modele)
        # Les 91 M de paramètres du vocabulaire multilingue sont gelés : le GPU (4 Go, ~2,5 Go
        # libres) ne tient pas AdamW sur les 135 M ; les ~43 M du transformeur restent entraînés.
        base.embeddings.word_embeddings.weight.requires_grad = False

        class Tete(torch.nn.Module):
            def __init__(self, base, n):
                super().__init__()
                self.base = base
                self.dropout = torch.nn.Dropout(0.1)
                self.sortie = torch.nn.Linear(base.config.dim, n * 3)
                self.n = n

            def forward(self, ids, masque):
                h = self.base(input_ids=ids, attention_mask=masque).last_hidden_state[:, 0]
                return self.sortie(self.dropout(h)).view(-1, self.n, 3)

        self.modele_ = Tete(base, len(self.codes)).to(self.peripherique_)

    def _lots(self, textes: list[str], batch: int):
        enc = self.tokeniseur_(
            textes, truncation=True, max_length=LONGUEUR_MAX, padding=True, return_tensors="pt"
        )
        for i in range(0, len(textes), batch):
            yield i, enc["input_ids"][i : i + batch], enc["attention_mask"][i : i + batch]

    def fit(self, textes, etats, textes_val, etats_val, journal=print):
        import torch
        from transformers import get_linear_schedule_with_warmup

        from minimedassist.nlp.metrics import extraction_report

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._construire()
        entrainables = [p for p in self.modele_.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(entrainables, lr=self.lr, weight_decay=0.01)
        pas_total = self.epochs * int(np.ceil(len(textes) / self.batch))
        planif = get_linear_schedule_with_warmup(optim, int(0.06 * pas_total), pas_total)
        echelle = torch.amp.GradScaler(enabled=self.peripherique_ == "cuda")
        y = torch.as_tensor(etats, dtype=torch.long)
        meilleur, self.historique_ = -1.0, []
        for epoque in range(self.epochs):
            self.modele_.train()
            ordre = np.random.default_rng(self.seed + epoque).permutation(len(textes))
            perte_totale = 0.0
            for i in range(0, len(ordre), self.batch):
                idx = ordre[i : i + self.batch]
                enc = self.tokeniseur_(
                    [textes[k] for k in idx], truncation=True, max_length=LONGUEUR_MAX,
                    padding=True, return_tensors="pt",
                )  # fmt: skip
                ids = enc["input_ids"].to(self.peripherique_)
                masque = enc["attention_mask"].to(self.peripherique_)
                cible = y[idx].to(self.peripherique_)
                with torch.autocast(self.peripherique_, enabled=self.peripherique_ == "cuda"):
                    logits = self.modele_(ids, masque)
                perte = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 3), cible.reshape(-1))
                optim.zero_grad()
                echelle.scale(perte).backward()
                echelle.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(entrainables, 1.0)
                echelle.step(optim)
                echelle.update()
                planif.step()
                perte_totale += float(perte)
            pred = self.predict(textes_val)
            f1 = extraction_report(etats_val, pred, self.codes, {})["f1_mentions"]
            self.historique_.append({"epoque": epoque + 1, "perte": perte_totale / (len(ordre) / self.batch),
                                     "f1_mentions_val": f1})  # fmt: skip
            journal(f"epoque {epoque + 1}: perte={self.historique_[-1]['perte']:.4f} F1 val={f1:.4f}")
            if f1 > meilleur:
                meilleur = f1
                self.meilleur_etat_ = {k: v.detach().cpu().clone() for k, v in self.modele_.state_dict().items()}
        self.modele_.load_state_dict(self.meilleur_etat_)
        return self

    def predict_proba(self, textes: list[str]) -> np.ndarray:
        import torch

        self.modele_.eval()
        ordre = np.argsort([len(t) for t in textes])  # lots de longueurs voisines : moins de remplissage
        sortie = np.zeros((len(textes), len(self.codes), 3), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(ordre), 32):
                idx = ordre[i : i + 32]
                enc = self.tokeniseur_(
                    [textes[k] for k in idx], truncation=True, max_length=LONGUEUR_MAX,
                    padding=True, return_tensors="pt",
                )  # fmt: skip
                with torch.autocast(self.peripherique_, enabled=self.peripherique_ == "cuda"):
                    logits = self.modele_(
                        enc["input_ids"].to(self.peripherique_),
                        enc["attention_mask"].to(self.peripherique_),
                    )
                sortie[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        return sortie

    def predict(self, textes: list[str]) -> np.ndarray:
        return self.predict_proba(textes).argmax(axis=2).astype(np.int8)

    def save(self, chemin):
        import torch

        torch.save(self.modele_.state_dict(), chemin)

    def load(self, chemin):
        import torch

        self._construire()
        self.modele_.load_state_dict(torch.load(chemin, map_location=self.peripherique_))
        return self
