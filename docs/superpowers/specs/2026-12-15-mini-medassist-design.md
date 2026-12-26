# Mini-MedAssist — document de conception

Date : 2026-12-15 · Statut : **à valider par l'étudiant** · Aucun code écrit, rien téléchargé.

## 1. Intention

Réaliser, pour un projet de cours de NLP, une version réduite de MedAssist : un copilote d'aide à la décision
clinique pour **médecins** (jamais pour patients). Le médecin saisit un récit libre **en français** ; le système
extrait les symptômes et antécédents (négation comprise), propose un différentiel top-5 calibré, applique des
drapeaux rouges, cite des sources, et s'abstient quand il n'est pas assez sûr. La décision revient toujours au médecin.

Pourquoi : montrer une chaîne NLP complète et **mesurée honnêtement**, dans l'esprit des workshops du prof
(W2 sac de mots → W3 LSTM → W4 embeddings → W5 attention + DistilBERT + Streamlit) : même jeu de données petit,
même découpage figé, modèles de plus en plus riches comparés sur le même test, écarts testés statistiquement,
déploiement Streamlit. Le prof a montré que l'écart entre modèles est souvent non significatif sur peu de
données ; ce projet doit assumer cette leçon, pas la cacher.

## 2. Objectifs, non-objectifs, anti-objectifs

**Objectifs**
- Extraction d'evidences depuis le texte libre français, avec négation, par **quatre familles de modèles** comparées.
- Différentiel top-5 calibré (ECE, Brier), abstention avec courbe couverture/précision.
- Drapeaux rouges déterministes, testés (TDD).
- Recherche de sources + citations (BM25), vérificateur simple de fidélité.
- Interface Streamlit, journal d'audit, rapport final, trois notebooks de démonstration.
- Tout tourne sur le PC de l'étudiant (RTX 3050 portable, 4 Go ; Python 3.12 Anaconda).

**Amendement du 2026-12-22 (demande de l'étudiant)** : un LLM local (Ollama) est ajouté **en option**, uniquement pour
reformuler un résultat déjà calculé. Il n'intervient ni dans l'extraction, ni dans le différentiel, ni dans les drapeaux rouges.

**Non-objectifs** : interactions médicamenteuses, entrée en arabe/anglais,
React/FastAPI/PostgreSQL/DVC/MLflow/CI, boucle de retour complexe, CIM-11, toute validation clinique.

**Anti-objectifs (échec même si « ça marche »)**
- Présenter un score sur données synthétiques comme une performance clinique.
- Toucher au jeu de test avant l'évaluation finale ; régler quoi que ce soit dessus.
- Une correspondance approximative silencieuse, ou un terme inconnu transformé en « absent ».
- Un chiffre dans le rapport sans script reproductible dans `eval/`.
- Des données patient réelles, où que ce soit.

## 3. Contraintes

- Python 3.10–3.12 (3.12.7 déjà présent). Environnement virtuel dédié ; `numpy<2.0` comme dans `requirements_w5.txt`.
- TensorFlow (CPU) pour le BiLSTM + attention, PyTorch pour DistilBERT, comme au Workshop 5.
- Licences consignées dans `data/SOURCES.md` **avant** toute ingestion. Aucun téléchargement sans accord explicite
  (fichier, taille, source indiqués).
- Aucune donnée personnelle dans les journaux ni les messages d'erreur ; l'interface avertit de ne saisir que des cas fictifs.
- Graine unique fixée, comme au Workshop 5 (`SEED = 42`).

## 4. Approches envisagées (pour l'extraction)

| | Principe | Pour | Contre |
|---|---|---|---|
| **A (retenue)** | Une classification par evidence à 3 états : non mentionnée / présente / niée | S'applique tel quel aux 4 familles ; étiquettes exactes ; fidèle aux workshops | Pas d'extrait exact (on surligne via l'attention du BiLSTM) |
| B | Étiquetage mot à mot (NER) | Extraits et portée de la négation | Hors cadre des workshops ; inadapté au sac de mots et à la moyenne de vecteurs |
| C | Règles et lexique seuls | Rapide, lisible | Pas un modèle appris ; gardé seulement comme **repère n° 0** |

Choix de l'étudiant : **A**, avec C en repère.

## 5. Conception

### 5.1 Données
- **DDXPlus** (patients synthétiques, CC BY 4.0, figshare article 20043374) : fichiers `release_evidences.json`,
  `release_conditions.json` et un CSV de patients. Échantillon stratifié de **20 000 patients** (14 000 / 3 000 / 3 000),
  limité aux **15 pathologies** les plus fréquentes. Découpage figé à l'ingestion (graine 42), sommes de contrôle vérifiées.
- Le projet suppose que DDXPlus fournit des libellés français pour les evidences et pathologies (à vérifier au
  téléchargement ; sinon, traduction manuelle du lexique, dont l'étudiant devra relire le résultat).
- **Evidences retenues : binaires uniquement** (mon choix : les evidences catégorielles ou à intensité compliquent
  le texte et la cible ; leur retrait peut baisser l'exactitude du différentiel, à mesurer et à signaler).
  La liste exacte (une quarantaine attendue) est fixée en M1 puis gelée.
- Âge et sexe sont fournis dans le récit (« Femme de 45 ans… ») et traités comme champs structurés, non extraits.
- **Négation** : DDXPlus ne code que les evidences présentes. Une evidence **niée** est une evidence absente du patient
  mais pertinente pour le différentiel (choisie parmi celles qui séparent la vraie pathologie de ses concurrentes) ;
  le récit la nie explicitement. Limite à écrire dans le rapport : la négation est simulée, pas observée.

### 5.2 Générateur de récits (français)
- Gabarits de phrases avec variantes : synonymes, ordre des phrases, négations (« pas de », « aucune », « sans »,
  « ne présente pas »), légères fautes, registre soutenu ou courant. Un récit par patient, donc aucune fuite entre splits.
- **Mon choix** : réserver environ 30 % des variantes de formulation à la validation et au test uniquement, pour mesurer
  la généralisation à des formulations jamais vues. Sinon les modèles apprennent les gabarits.
- **30 récits écrits et étiquetés à la main** + **~20 urgences écrites à la main** (pour les drapeaux rouges, avec quelques
  cas bénins pour les faux positifs). Ces textes sont de l'étudiant, pas générés : je peux proposer un brouillon, mais
  l'étiquetage final doit être fait et relu par lui. Ils servent à mesurer l'écart synthétique / manuel.

### 5.3 Extraction : modèles comparés
Cible : pour chaque evidence retenue, 3 états. Quatre familles + repère :
0. **Règles + lexique** avec négation (repère, non appris).
1. **TF-IDF + régression logistique** (un classifieur par evidence ; le Workshop 2 utilisait Naive Bayes, à comparer si le temps le permet).
2. **Word2Vec entraîné sur nos récits** + moyenne (Workshop 4 ; `gensim`, pas de téléchargement lourd).
3. **BiLSTM + attention** (Keras, couche d'attention du Workshop 5, poids visualisables).
4. **DistilBERT multilingue** fine-tuné (PyTorch ; `distilbert-base-multilingual-cased`, ~540 Mo à télécharger).
   Entraînement sur GPU avec torch CUDA si possible, sinon CPU (plus lent) : décision à l'installation.

Protocole : mêmes données, réglages sur la **validation uniquement**, 3 à 5 graines pour les modèles neuronaux
(moyenne ± écart-type), comparaisons appariées par bootstrap sur le F1 (les tests de McNemar du workshop ne
s'appliquent pas directement à du multi-étiquettes). Métriques : précision, rappel, F1 par type (symptôme/antécédent)
et par état (présente/niée), F1 de la seule négation. Sur récits générés **et** sur les 30 récits manuels.

### 5.4 Différentiel, calibration, abstention
- Régression logistique sur les evidences, entraînée sur les **vraies** evidences, testée sur celles extraites par le meilleur
  extracteur : on mesure ce que les erreurs d'extraction coûtent au diagnostic.
- Entrée du classifieur : un indicateur « présente » par evidence plus âge et sexe ; « niée » et « non mentionnée » valent 0
  (choix de ma part, simple ; les négations servent surtout à l'évaluation de l'extraction et aux questions utiles).
- Calibration par température sur la validation ; ECE et Brier avant/après ; top-1/3/5 ; exactitude par pathologie, sexe, âge.
- Abstention : seuil sur la confiance, choisi sur la validation (précision cible fixée avant de regarder) ; courbe
  couverture/précision ; en cas d'abstention, liste des informations manquantes = evidences les plus discriminantes non encore mentionnées.

### 5.5 Drapeaux rouges
- ~10 règles déterministes, indépendantes de tout modèle appris, appliquées au texte normalisé (douleur thoracique avec
  dyspnée, déficit neurologique brutal, idées suicidaires, signes d'anaphylaxie, etc.), chacune testée en TDD.
- En cas de négation ambiguë, la règle **alerte** (priorité à la sécurité). Mesures : rappel sur les urgences manuelles
  (objectif proche de 100 %) et taux de faux positifs sur les cas bénins manuels.
- Les règles ne remplacent pas un avis médical ; la liste exacte des signes est à valider par l'étudiant avec une source citée.

### 5.6 Recherche de sources et citations
- 15 pages courtes (une par pathologie), français, **licence vérifiée et consignée avant ingestion**. Piste : Wikipédia FR
  (CC BY-SA, attribution requise). L'étudiant valide la liste avant que j'ingère quoi que ce soit.
- BM25 (`rank_bm25`) sur passages ; embeddings multilingues = bonus seulement. Mesure : hit@k (la page retrouvée concerne la
  pathologie prédite). Vérificateur simple : un passage cité doit être retrouvé verbatim dans la source ; sinon « preuves insuffisantes ».
- La recherche est la première partie à couper si le temps manque.

### 5.7 Sortie, interface, journal
- Sortie JSON typée (Pydantic v2, `extra="forbid"`) : drapeaux_rouges, evidences_extraites, differentiel (avec sources),
  questions_utiles, confiance_globale, abstention, informations_manquantes, avertissement (format de votre rapport).
- Interface Streamlit (`app.py`, comme la section 35 du Workshop 5) : bandeau permanent « Aide à la décision — ne remplace pas
  le jugement médical », saisie, drapeaux rouges en premier, top-5, mots regardés, sources, abstention, boutons valider/rejeter.
- Journal d'audit en JSON Lines : entrée, version des modèles, sortie, décision. Aucune donnée réelle.

## 6. Jalons

| Jalon | Livrable | Porte de validation (chiffres mesurés) |
|---|---|---|
| M0 | `git init` **dans le dossier du projet** (le dépôt Git actuel est celui de tout le dossier personnel, à ne pas utiliser), environnement, `CLAUDE.md`, `data/SOURCES.md`, schémas Pydantic, tests de base | Tests verts, licences consignées |
| M1 | Ingestion de l'échantillon, split figé, classifieur de base + calibration | Top-1/3/5, ECE, Brier sur validation |
| M2 | Générateur de récits, extracteurs 0 à 4, notebook | F1 d'extraction (générés et 30 manuels), négation, écarts testés |
| M3 | Drapeaux rouges, recherche et citations, abstention, chaîne complète | Rappel drapeaux ; hit@k ; courbe couverture/précision |
| M4 | Streamlit, journal, **évaluation finale unique sur le test**, rapport, fiche du modèle | Tableau final, analyse d'erreurs, limites |

Après chaque jalon : tests et évaluation lancés, chiffres réels montrés, attente de la validation de l'étudiant.
Ordre de coupe si le temps manque : recherche de sources → Word2Vec → embeddings bonus. Jamais : drapeaux rouges, test unique, honnêteté des limites.

## 7. Ce qui reste à décider ou à fournir (par l'étudiant)

1. **Échéance du rendu et taille de l'équipe** (non communiquées) : elles fixent la ligne de coupe.
2. **Les 30 récits manuels et ~20 urgences** : qui les écrit, et quand.
3. **Accords de téléchargement**, un par un : DDXPlus (taille à confirmer sur figshare), DistilBERT multilingue (~540 Mo),
   torch (CUDA ~2,5 Go ou CPU ~250 Mo), tensorflow-cpu, gensim, rank_bm25, streamlit.
4. **Liste des 15 pages sources** et leur licence.
5. Liste finale des 15 pathologies et des evidences retenues : fixée sur les données en M1, avec votre accord.

## 8. Risques connus (à écrire dans le rapport)

- Données simulées et textes par gabarits : les scores peuvent être très élevés sans valeur clinique.
- Négation simulée ; petit corpus de sources ; aucune validation clinique ; biais éventuels du jeu DDXPlus (âge, sexe, pathologies).
- Écarts entre modèles probablement non significatifs sur certaines comparaisons : le dire, comme le fait le Workshop 5.
