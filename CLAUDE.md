# Mini-MedAssist — règles du projet

Copilote d'aide à la décision clinique pour **médecins** (jamais pour patients), projet de cours de NLP.
Le système suggère, explique et cite ; la décision finale revient toujours au médecin.

Documents de référence : `docs/superpowers/specs/2026-12-15-mini-medassist-design.md` (conception, autorité)
et `docs/superpowers/plans/` (plans d'implémentation).

## Principes non négociables
- **Pas de réponse sans source** : toute justification cite un passage (id, titre, version) ; sinon « preuves insuffisantes ».
- **Abstention plutôt qu'erreur** : seuil de confiance choisi sur la validation, jamais sur le test.
- **Drapeaux rouges** : règles déterministes testées (TDD), indépendantes de tout modèle appris.
- **Aucune donnée patient réelle.** Données synthétiques ou sous licence uniquement.
- **Licences d'abord** : consigner la licence de chaque source dans `data/SOURCES.md` AVANT de l'ingérer.
- **Jeu de test** : figé à l'ingestion (graine 42), jamais utilisé pour entraîner, régler, calibrer ou choisir.
  Une seule évaluation finale (M4). `load_split("test")` exige `final_evaluation=True`.
- **Aucun chiffre sans script reproductible** dans `eval/`. Une mauvaise métrique se dit et s'analyse.
- **Jamais de correspondance approximative silencieuse** : un terme ou code inconnu reste « inconnu » (erreur explicite).
- Sorties JSON strictement typées (Pydantic v2, `extra="forbid"`), textes obligatoires non vides.
- Messages d'erreur en français, **sans donnée personnelle** ni ligne de patient.

## Méthode
- TDD : test écrit et vu en échec avant chaque code ; tests verts et `ruff check` propre avant commit.
- **Aucun téléchargement ni installation sans accord explicite** de l'étudiant (fichier, taille, source).
- Ne jamais présenter un résultat comme atteint s'il n'est pas mesuré ; dire ce qui n'a pas été vérifié.
- Python 3.12, venv `.venv`, `numpy<2.0`. Commandes : `.venv\Scripts\python -m pytest -q`, `.venv\Scripts\ruff check .`.
