# Mini-MedAssist — M0 (fondations) et M1 (classifieur calibré) — plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Poser le dépôt et ses garde-fous (M0), puis ingérer un échantillon figé de DDXPlus et mesurer un différentiel top-5 calibré sur la validation (M1).

**Architecture:** Package Python `minimedassist` (dossier `src/`), fichiers plats sans base de données. `data/` ingère et fige le découpage ; `differential/` contient métriques, calibration et modèles ; `eval/` contient les scripts reproductibles qui produisent chaque chiffre du rapport. Le jeu de test est inaccessible par code tant qu'on ne passe pas `final_evaluation=True` (réservé à M4).

**Tech Stack:** Python 3.12 (venv), pandas, numpy<2.0, scikit-learn, pydantic v2, matplotlib, pytest, ruff, nbformat/nbclient. TensorFlow, torch, gensim, streamlit, rank_bm25 : **pas avant M2**.

**Spec:** `docs/superpowers/specs/2026-12-15-mini-medassist-design.md`

## Global Constraints

- Python 3.12 dans un venv dédié `.venv` du dossier du projet ; `numpy>=1.24,<2.0`.
- Graine unique `SEED = 42` ; découpage 14 000 / 3 000 / 3 000 sur 20 000 patients, 15 pathologies les plus fréquentes, figé à l'ingestion.
- Jeu de test jamais lu, ni pour entraîner, ni pour régler, ni pour calibrer ; réglages (C, température) sur la validation uniquement.
- Licence de chaque source consignée dans `data/SOURCES.md` **avant** son ingestion.
- **Aucun téléchargement ni installation sans accord explicite de l'étudiant** (fichier, taille, source). Chaque étape marquée **GATE** s'arrête et demande.
- Evidences binaires uniquement (`data_type` = `B`) ; un code inconnu du catalogue **lève une erreur**, jamais ignoré en silence.
- Messages d'erreur et chaînes d'interface en français, sans données patient.
- Aucun chiffre de performance sans script dans `eval/` ; `ruff check` propre avant chaque commit.
- Messages de commit terminés par la ligne `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.
- Commandes en PowerShell ; Python = `.venv\Scripts\python`.

## Review Focus

1. Champ `EVIDENCES` avec entrées à valeur (`E_55_@_V_12`) ou chaîne mal formée : les valeurs sont comptées et écartées ; le malformé lève une erreur sans reproduire la ligne. (Tâche 5)
2. Code d'evidence absent du catalogue : erreur explicite, pas d'abandon silencieux. (Tâche 5)
3. Relancer l'ingestion avec la même graine donne exactement les mêmes identifiants ; un fichier source dont le md5 diffère est refusé. (Tâches 3 et 6)
4. Lecture du test sans `final_evaluation=True`, ou manifeste altéré : refus. (Tâche 6)
5. Calibration : confiance parfaite (log-perte nulle) ou probabilités à 0 ne produisent ni NaN ni température hors bornes `[0.05, 20.0]`. (Tâche 8)
6. Sortie JSON : probabilité hors de [0, 1], champ en trop, texte vide, abstention sans informations manquantes, argument sans source : rejetés. (Tâche 2)

---

## File Structure

| Fichier | Responsabilité |
|---|---|
| `pyproject.toml`, `requirements.txt`, `.gitignore` | paquet, dépendances, ruff, pytest |
| `CLAUDE.md`, `README.md`, `data/SOURCES.md` | règles du projet, démarrage, licences |
| `src/minimedassist/schemas.py` | schémas Pydantic de la sortie système |
| `src/minimedassist/data/fetch.py` | md5, téléchargement figshare vérifié |
| `src/minimedassist/data/catalog.py` | lecture de `release_evidences.json` et `release_conditions.json` |
| `src/minimedassist/data/patients.py` | lecture du zip de patients, analyse du champ EVIDENCES |
| `src/minimedassist/data/split.py` | sélection des pathologies, échantillon, découpage figé, garde du test |
| `src/minimedassist/data/features.py` | evidences retenues, matrice de caractéristiques |
| `src/minimedassist/differential/metrics.py` | top-k, ECE, Brier |
| `src/minimedassist/differential/calibration.py` | température, calibration à validation croisée |
| `src/minimedassist/differential/model.py` | a priori, régression logistique |
| `eval/m1_baseline.py` | script M1 reproductible et rapports `eval/reports/` |
| `notebooks/M1_classifieur_calibre.ipynb` | récit de la démarche M1 |
| `tests/` | un fichier de test par module |

---

### Task 1: Dépôt, environnement, règles (M0)

**Files:** Create `pyproject.toml`, `requirements.txt`, `.gitignore`, `CLAUDE.md`, `README.md`, `data/SOURCES.md`, `src/minimedassist/__init__.py`, `tests/test_package.py`

**Interfaces:** Produces: paquet importable `minimedassist` avec `__version__ = "0.1.0"`.

- [ ] **Step 1: GATE.** Demander l'accord pour créer `.venv` et installer : `pandas>=2.0`, `numpy>=1.24,<2.0`, `scikit-learn>=1.3`, `pydantic>=2`, `matplotlib>=3.7`, `pytest`, `ruff`, `nbformat`, `nbclient`, `ipykernel`. Écrire ces lignes dans `requirements.txt`.
- [ ] **Step 2:** `git init` **dans le dossier du projet** (le dépôt du dossier personnel parent ne doit pas être utilisé : vérifier avec `git rev-parse --show-toplevel` que la racine est bien le dossier du projet). `.gitignore` : `.venv/`, `data/raw/`, `data/processed/`, `models/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.pyc`.
- [ ] **Step 3: Write the failing test** `tests/test_package.py::test_version` : `import minimedassist; assert minimedassist.__version__ == "0.1.0"`.
- [ ] **Step 4:** `pyproject.toml` avec backend setuptools, `src` layout, `requires-python = ">=3.10,<3.13"`, `[tool.pytest.ini_options] testpaths=["tests"]`, `[tool.ruff]` ligne 100 et règles `E,F,I`. Créer le venv avec l'interpréteur Python 3.12 existant, `pip install -r requirements.txt` puis `pip install -e .`.
- [ ] **Step 5:** Écrire `CLAUDE.md` (principes de la spec §2 et §3 : sources, abstention, drapeaux rouges déterministes, test unique, pas de donnée réelle, jamais de correspondance approximative, chiffres seulement via `eval/`), `README.md` (trois commandes : installer, entraîner/évaluer M1, tests) et `data/SOURCES.md` avec une ligne DDXPlus : licence « **à confirmer** (README figshare ; le rapport indique CC BY 4.0) », statut « non ingérée ».
- [ ] **Step 6:** `.venv\Scripts\python -m pytest -q` → 1 passed ; `.venv\Scripts\ruff check .` → sans erreur.
- [ ] **Step 7: Commit** `chore: squelette du projet, règles et licences (M0)`.

### Task 2: Schémas de sortie (M0)

**Files:** Create `src/minimedassist/schemas.py` · Test `tests/test_schemas.py`

**Interfaces:** Produces (tous `extra="forbid"`, textes vides refusés après `strip`) :
`AVERTISSEMENT = "Aide à la décision — la décision finale revient au médecin."`, `SourceRef(id, titre, version)`, `RedFlag(signe, action, regle)`, `ExtractedEvidence(code, libelle, etat: Literal["presente","niee"], extrait: str | None)`, `DifferentialItem(pathologie, probabilite: float, arguments_pour: list[str], arguments_contre: list[str], sources: list[SourceRef])`, `MedAssistOutput(drapeaux_rouges, evidences_extraites, differentiel, questions_utiles, confiance_globale, abstention, informations_manquantes, avertissement)`.

- [ ] **Step 1: Write the failing tests** : sortie minimale valide acceptée (`avertissement` par défaut = `AVERTISSEMENT`) ; chacun de ces cas lève `ValidationError` : champ inconnu ; `probabilite=1.2` ; `confiance_globale=-0.1` ; `RedFlag(signe="  ", ...)` ; `abstention=True` avec `informations_manquantes=[]` ; plus de 5 éléments dans `differentiel` ; `differentiel` non trié par probabilité décroissante ; un `DifferentialItem` avec `arguments_pour` non vide et `sources=[]` ; `avertissement` modifié.
- [ ] **Step 2:** Run `pytest tests/test_schemas.py -v` → FAIL (module absent).
- [ ] **Step 3: Implement** les modèles ci-dessus ; validateurs `model_validator` avec messages **en français** (par ex. « Une affirmation sans source est interdite »).
- [ ] **Step 4:** Run → tous PASS ; `ruff check`.
- [ ] **Step 5: Commit** `feat: schémas Pydantic stricts de la sortie`.

### Task 3: Récupération vérifiée de DDXPlus (M1)

**Files:** Create `src/minimedassist/data/__init__.py`, `src/minimedassist/data/fetch.py` · Test `tests/test_fetch.py`

**Interfaces:** Produces :
`DDXPLUS_FILES: dict[str, tuple[int, str]]` (nom → taille, md5) valant exactement :
`README.md` (7617, `4f4cf9c153bb86157b53a2610bae9e00`), `release_evidences.json` (198524, `7a179f8885b2c54677d934b35eaa9ba5`), `release_conditions.json` (26793, `8bfa78b9bd3e1f8fba359fd663b0f637`), `release_validate_patients.zip` (18706053, `e4db88e9082f18410de6fd0cb7e74d18`).
`md5_of(path: Path) -> str` · `verify_file(path: Path, name: str) -> None` (lève `ValueError` en français si taille ou md5 diffère) · `fetch_ddxplus(dest: Path, names: list[str]) -> list[Path]` (interroge `https://api.figshare.com/v2/articles/20043374`, télécharge chaque `download_url`, vérifie, ne ré-télécharge pas un fichier déjà valide).

- [ ] **Step 1: Write the failing tests** : `md5_of` d'un fichier contenant `b"abc"` égale `900150983cd24fb0d6963f7d28e17f72` ; `verify_file` accepte un fichier conforme (en patchant `DDXPLUS_FILES` avec une entrée de test) et lève `ValueError` pour un fichier altéré ; `fetch_ddxplus` ne fait aucun appel réseau si le fichier est déjà valide (monkeypatch qui échoue sur tout appel réseau).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implémenter avec `hashlib` et `urllib.request` (aucune dépendance ajoutée). **Step 4:** Run → PASS. **Step 5: Commit** `feat: récupération vérifiée des fichiers DDXPlus`.
- [ ] **Step 6: GATE (licence).** Demander l'accord de télécharger **seulement** `README.md` (7,6 Ko, figshare 20043374) dans `data/raw/ddxplus/`. Le lire, relever la licence et l'exiger de l'étudiant : mettre à jour `data/SOURCES.md` (licence confirmée, date, URL). Si elle diffère de CC BY 4.0, s'arrêter et en parler.
- [ ] **Step 7: GATE.** Demander l'accord pour les trois autres fichiers (199 Ko, 27 Ko, 18,7 Mo). Les télécharger via `fetch_ddxplus`. Commit de `data/SOURCES.md` : `docs: licence DDXPlus confirmée`.

### Task 4: Catalogue des evidences et pathologies (M1)

**Files:** Create `src/minimedassist/data/catalog.py` · Test `tests/test_catalog.py`

**Interfaces:** Produces `@dataclass(frozen=True) Evidence(code: str, libelle_fr: str | None, libelle_en: str, is_antecedent: bool, binary: bool)` ; `Condition(name: str, name_fr: str | None)` ; `load_evidences(path: Path) -> dict[str, Evidence]` ; `load_conditions(path: Path) -> dict[str, Condition]`.

- [ ] **Step 1: Inspecter** les vrais fichiers téléchargés : afficher les clés d'une evidence et d'une condition ; confirmer le nom des champs (attendu : `question_fr`, `question_en`, `is_antecedent`, `data_type` avec `B` pour binaire ; `cond-name-fr`, `cond-name-eng`) et **dire à l'étudiant si les libellés français existent** (hypothèse de la spec §5.1). Si non : s'arrêter et en discuter.
- [ ] **Step 2: Write the failing tests** sur de petits fichiers JSON fabriqués dans `tmp_path` et reproduisant la structure réelle : une evidence binaire, une catégorielle (`binary=False`), une condition ; un fichier à structure inattendue lève `ValueError` en français.
- [ ] **Step 3:** Run → FAIL. **Step 4:** Implémenter. **Step 5:** Run → PASS. **Step 6: Commit** `feat: catalogue des evidences et pathologies`.

### Task 5: Lecture des patients et analyse des evidences (M1)

**Files:** Create `src/minimedassist/data/patients.py` · Test `tests/test_patients.py`

**Interfaces:** Consumes `Evidence` (Tâche 4). Produces :
`parse_evidences(raw: str, catalog: dict[str, Evidence]) -> tuple[list[str], int]` : codes binaires présents (triés, sans doublon) et nombre d'entrées non binaires écartées ; code de base = partie avant `_@_` ; erreur `ValueError` français si la chaîne n'est pas une liste ou si un code de base est absent du catalogue.
`read_patients_zip(path: Path, catalog) -> pd.DataFrame` colonnes : `row_id` (position 0 dans le CSV), `age: int`, `sex: str` (`F`/`M`), `pathology: str`, `evidences: list[str]`, `n_nonbinary: int`.

- [ ] **Step 1: Write the failing tests** : `parse_evidences("['E_91', 'E_55_@_V_12', 'E_91']", cat)` renvoie `(["E_91"], 1)` avec `E_55` non binaire ; une chaîne `"E_91"` sans crochets lève `ValueError` dont le message **ne contient pas** la chaîne reçue ; `"['E_999']"` (inconnu) lève `ValueError`. `read_patients_zip` sur un zip fabriqué (colonnes `AGE,SEX,PATHOLOGY,EVIDENCES,DIFFERENTIAL_DIAGNOSIS,INITIAL_EVIDENCE`) renvoie le bon nombre de lignes et `row_id` 0..n-1.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implémenter avec `ast.literal_eval` protégé par `try`. **Step 4:** PASS. **Step 5:** Lire le vrai zip : afficher les colonnes réelles ; si elles diffèrent, ajuster et mettre à jour le test. **Step 6: Commit** `feat: lecture des patients DDXPlus`.

### Task 6: Échantillon, découpage figé, garde du test (M1)

**Files:** Create `src/minimedassist/data/split.py` · Test `tests/test_split.py`

**Interfaces:** Consumes le DataFrame de la Tâche 5. Produces :
`SEED = 42`, `SPLIT_SIZES = {"train": 14000, "val": 3000, "test": 3000}`
`select_top_pathologies(df, k: int = 15) -> list[str]` (par fréquence décroissante, ex æquo par nom)
`make_sample_and_split(df, pathologies: list[str], sizes: dict[str, int] = SPLIT_SIZES, seed: int = SEED) -> pd.DataFrame` (colonne `split` ajoutée ; stratifié par pathologie ; lève `ValueError` si l'effectif disponible est inférieur à la somme des tailles ou si une pathologie a moins de 3 patients)
`write_frozen(sample: pd.DataFrame, source_md5: str, out_dir: Path) -> None` : écrit `patients_sample.csv` (evidences jointes par `|`) et `split_manifest.json` (graine, md5 source, pathologies, sha256 de la liste d'identifiants de chaque split)
`load_split(name: str, *, final_evaluation: bool = False, data_dir: Path = ...) -> pd.DataFrame` : relit le CSV, **recalcule et compare les sha256**, refuse `name == "test"` si `final_evaluation` est faux (`PermissionError` en français).

- [ ] **Step 1: Write the failing tests** sur un DataFrame fabriqué (3 pathologies, 600 patients) : tailles de splits exactes ; aucun `row_id` dans deux splits ; deux appels avec la graine 42 donnent les mêmes identifiants, la graine 43 en donne d'autres ; proportions par pathologie dans chaque split à ±1 patient de la proportion globale ; `load_split("test")` lève `PermissionError` ; `load_split("test", final_evaluation=True)` fonctionne ; altérer une ligne du CSV fait lever `ValueError` au chargement de `train` ; trop peu de patients lève `ValueError`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implémenter (stratification via `train_test_split` de scikit-learn ou tirage par groupe, au choix de l'exécutant). **Step 4:** PASS.
- [ ] **Step 5:** Sur les vrais fichiers : lire le zip, choisir les 15 pathologies, **afficher leur liste et leurs effectifs à l'étudiant (GATE : accord sur la liste)**, puis écrire `data/processed/`. Mettre à jour `SOURCES.md` (statut « ingérée »). Relancer pour vérifier que les sha256 sont identiques.
- [ ] **Step 6: Commit** `feat: échantillon DDXPlus figé et garde du jeu de test`.

### Task 7: Evidences retenues et caractéristiques (M1)

**Files:** Create `src/minimedassist/data/features.py` · Test `tests/test_features.py`

**Interfaces:** Produces :
`MIN_SUPPORT = 200`
`select_evidences(train: pd.DataFrame, catalog, min_support: int = MIN_SUPPORT) -> list[str]` : codes binaires présents chez au moins `min_support` patients **du train**, triés ;
`build_features(df: pd.DataFrame, evidence_codes: list[str]) -> np.ndarray` (float32, `n × (len(codes)+2)` : un indicateur « présente » par evidence, `age/100`, `1.0 si sex == "M" sinon 0.0`) ;
`freeze_evidences(codes, catalog, path: Path)` / `load_frozen_evidences(path) -> list[str]` (JSON avec code, libellés, `is_antecedent`).

- [ ] **Step 1: Write the failing tests** : support exactement égal à `min_support` retenu, `min_support-1` écarté ; une evidence non binaire n'est jamais retenue ; forme et valeurs de `build_features` sur 2 patients fabriqués ; un code gelé inconnu du catalogue lève `ValueError`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implémenter. **Step 4:** PASS.
- [ ] **Step 5: GATE.** Sur les vraies données, afficher le nombre et la liste des evidences retenues (code, libellé, symptôme/antécédent, support). Attendu environ 40 ; si l'écart est grand, le dire. Après accord, écrire `data/processed/evidences_frozen.json`.
- [ ] **Step 6: Commit** `feat: evidences retenues et caractéristiques`.

### Task 8: Métriques et calibration (M1)

**Files:** Create `src/minimedassist/differential/__init__.py`, `metrics.py`, `calibration.py` · Test `tests/test_metrics.py`, `tests/test_calibration.py`

**Interfaces:** Produces (probabilités = tableau `n × K`, `y` = entiers `0..K-1`) :
`topk_accuracy(probs, y, k: int) -> float` · `expected_calibration_error(probs, y, n_bins: int = 15) -> float` (confiance de la classe prédite, 15 intervalles de largeur égale, moyenne pondérée de `|exactitude − confiance|`) · `brier_score(probs, y) -> float` (moyenne sur les patients de `Σ_k (p_k − 1[y=k])²`)
`softmax(logits) -> np.ndarray` · `fit_temperature(logits, y, bounds: tuple[float, float] = (0.05, 20.0)) -> float` (minimise la log-perte, `scipy.optimize.minimize_scalar` borné) · `apply_temperature(logits, T) -> np.ndarray` (probabilités) · `cross_fitted_report(logits, y, seed: int = 42) -> dict` : 2 plis ; la température est ajustée sur un pli et évaluée sur l'autre ; renvoie ECE et Brier avant/après (moyennes des deux plis) et la température finale ajustée sur toute la validation.

- [ ] **Step 1: Write the failing tests** à valeurs calculées à la main : `topk_accuracy` sur 3 lignes à classement connu pour `k=1` et `k=2` ; `brier_score` d'une prédiction parfaite = 0.0 et d'une prédiction uniforme sur 4 classes = 0.75 ; ECE d'une prédiction toujours juste avec confiance 1.0 = 0.0, et d'une confiance 1.0 avec 50 % de réussite = 0.5 ; `softmax` somme à 1 et ne produit pas de NaN pour des logits de 1000 ; `fit_temperature` sur des logits sur-confiants (`logits × 5`, étiquettes tirées de la vraie distribution avec graine fixe) renvoie `T > 2` ; sur des logits parfaitement séparés renvoie une valeur dans `[0.05, 20.0]` sans NaN ; `cross_fitted_report` renvoie les clés `ece_before, ece_after, brier_before, brier_after, temperature` et `ece_after <= ece_before` sur le cas sur-confiant.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implémenter ; écrêter les probabilités à `[1e-12, 1]` pour la log-perte. **Step 4:** PASS. **Step 5: Commit** `feat: métriques et calibration par température`.

### Task 9: Modèles de base (M1)

**Files:** Create `src/minimedassist/differential/model.py` · Test `tests/test_model.py`

**Interfaces:** Consumes `topk_accuracy`, `softmax`. Produces :
`class PriorBaseline` (`fit(y)`, `predict_proba(n: int) -> np.ndarray`, fréquences de classes du train)
`train_logreg(X, y, C: float, seed: int = 42) -> LogisticRegression` (multinomial, `max_iter=2000`)
`tune_C(X_tr, y_tr, X_val, y_val, grid=(0.01, 0.1, 1.0, 10.0, 100.0)) -> float` : choisit le C de plus faible log-perte **sur la validation** (ex æquo : le plus petit C)
`logits_of(model, X) -> np.ndarray` (`decision_function`).

- [ ] **Step 1: Write the failing tests** sur un jeu fabriqué à 3 classes séparables : `PriorBaseline.predict_proba(5)` a la forme `(5, 3)` et somme 1 ; `train_logreg` atteint 100 % de top-1 ; `tune_C` renvoie un élément de la grille ; `logits_of` a la forme `(n, 3)` ; deux entraînements avec la même graine donnent les mêmes logits.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implémenter. **Step 4:** PASS. **Step 5: Commit** `feat: a priori et régression logistique`.

### Task 10: Script d'évaluation M1 et rapport (M1)

**Files:** Create `eval/m1_baseline.py`, `eval/reports/.gitkeep` · Test `tests/test_m1_baseline.py`

**Interfaces:** Consumes les Tâches 6 à 9. Produces `run_m1(data_dir: Path, out_dir: Path) -> dict` ; ligne de commande `python eval/m1_baseline.py` ; écrit `eval/reports/m1_validation.json` et `eval/reports/m1_validation.md`. Contenu : taille de chaque split, 15 pathologies, nombre d'evidences, `C` retenu, et pour la **validation seulement** : a priori et régression logistique (top-1/3/5), ECE et Brier avant/après calibration (via `cross_fitted_report`), température finale, exactitude par pathologie, par sexe, par tranche d'âge (`<18`, `18-39`, `40-64`, `>=65`), et une phrase de limite (données simulées, evidences binaires seulement).

- [ ] **Step 1: Write the failing test** : construire un petit jeu de données fabriqué dans `tmp_path` (écrit via `write_frozen`), lancer `run_m1`, vérifier la présence de toutes les clés ci-dessus ; **le test split n'est jamais lu** (monkeypatch faisant échouer `load_split("test", ...)`) ; deux exécutions produisent un JSON identique octet pour octet.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implémenter. **Step 4:** PASS.
- [ ] **Step 5: GATE de fin de M1.** Lancer sur les vraies données ; **montrer à l'étudiant les chiffres tels quels** (y compris s'ils sont très élevés, et rappeler la limite « jeu simulé ») ; relancer une seconde fois et vérifier que le JSON est identique ; attendre sa validation avant M2.
- [ ] **Step 6: Commit** `feat: évaluation M1 reproductible sur la validation`.

### Task 11: Notebook de démonstration M1

**Files:** Create `notebooks/M1_classifieur_calibre.ipynb` · Test `tests/test_notebook.py`

- [ ] **Step 1: Write the failing test** : exécuter le notebook avec `nbclient` ; échec si une cellule lève une erreur.
- [ ] **Step 2:** Créer le notebook (français, style des workshops : texte, puis code) avec ces sections : objectif et limites ; données (effectifs, pathologies, evidences retenues) ; pourquoi le test est verrouillé ; a priori contre régression logistique ; diagramme de fiabilité avant/après calibration (matplotlib) ; analyse par pathologie, sexe et âge ; ce qu'on retient et ce qu'on ne peut pas affirmer. Il **lit** `eval/reports/m1_validation.json`, il ne recalcule aucun chiffre.
- [ ] **Step 3:** Run le test → PASS. **Step 4: Commit** `docs: notebook M1`.

---

## Self-review

- **Couverture de la spec (M0 et M1)** : dépôt, `CLAUDE.md`, `SOURCES.md`, schémas, tests (T1, T2) ; ingestion, échantillon, split figé, evidences binaires, classifieur, calibration, top-1/3/5, ECE, Brier, analyse par pathologie, sexe, âge (T3 à T10) ; notebook par jalon (T11). Le générateur de récits, les extracteurs, les drapeaux rouges, la recherche et Streamlit sont **volontairement absents** : jalons M2 à M4, plans séparés.
- **Cohérence des types** : `Evidence` (T4) est utilisée par T5 et T7 ; `row_id` (T5) est conservé par T6 ; `load_split` (T6) est le seul accès aux données dans T10 ; les noms `topk_accuracy`, `softmax`, `cross_fitted_report` sont identiques dans T8, T9 et T10.
- **Écart notable avec la spec** : la spec dit « sommes de contrôle vérifiées » ; le plan les code en dur (valeurs lues sur l'API figshare le 2026-12-15). Les évaluations par pathologie sur 3 000 patients de validation donneront de petits effectifs par classe (~200) : à signaler dans le rapport.
- **À confirmer en exécution** : noms exacts des champs JSON et des colonnes CSV (T4 step 1, T5 step 5), existence des libellés français, licence réelle (T3 step 6).
