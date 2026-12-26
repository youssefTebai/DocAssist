# Explication par LLM local (Ollama)

« Accepté » veut dire qu'aucun écart n'a été détecté par mots-clés. Aucun médecin n'a relu ces textes.

## Récits manuels (ont servi à la mise au point : chiffre optimiste)

Modèle `qwen3:4b-instruct`, température 0. 30 récits avec un différentiel, 0 abstention(s) du système (pas d'appel au LLM).

- Textes acceptés par le contrôle : **30 / 30**
- Durée : médiane **4 s**, maximum 14 s

Refus :

- aucun

Trois premiers textes acceptés :

> Le système propose d'abord Exacerbation aigue de MPOC et/ou surinfection associée (88 %), puis Bronchiectasies (7 %). Le récit rapporte BPCO, toux, essoufflement, toux productive, statut de fumeur quotidien. Pas de crachats sanglants, pas de fièvre.

> Le système propose d'abord IVRS ou virémie (49 %), puis Possible influenza ou syndrome virémique typique (46 %). Le récit rapporte fréquentation d'une garderie, fièvre, frissons, mal de gorge. Pas de congestion nasale, pas de toux.

> Le système propose d'abord Laryngite aigue (99 %), puis Épiglottite (1 %). Le récit rapporte toux, vaccins à jour, modification de la voix, fréquentation d'une garderie, fièvre. Pas d'essoufflement.


## Récits de validation tirés au sort (second tirage, graine 42, jamais vus avant)

Modèle `qwen3:4b-instruct`, température 0. 29 récits avec un différentiel, 1 abstention(s) du système (pas d'appel au LLM).

- Textes acceptés par le contrôle : **29 / 29**
- Durée : médiane **8 s**, maximum 28 s

Refus :

- aucun

Trois premiers textes acceptés :

> Le système propose d'abord Otite moyenne aigue (OMA) (34 %), puis Laryngite aigue (25 %). Le récit rapporte toux, fièvre. Pas d'antécédent de pneumonie, pas de gonflement, pas de congestion nasale, pas de frissons.

> Le système propose d'abord Bronchiectasies (100 %). Le récit rapporte antécédent de pneumonie, asthme, crachats sanglants, essoufflement. Pas de douleurs musculaires, pas de toux, pas de sifflements respiratoires, pas de douleur, pas de statut de fumeur quotidien.

> Le système propose d'abord IVRS ou virémie (100 %). Le récit rapporte douleurs musculaires, congestion nasale, toux, exposition régulière à la fumée de cigarette, foyer d'au moins quatre personnes, fréquentation d'une garderie, sueurs abondantes, douleur, toux productive, statut de fumeur quotidien, fièvre, mal de gorge. Pas de rhume récent, pas d'asthme, pas de rougeurs cutanées, pas de fatigue, pas de vaccins à jour, pas de terrain allergique.
