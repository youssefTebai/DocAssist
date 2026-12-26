# Mini-MedAssist

Copilote d'aide à la décision clinique **pour médecins** — projet de cours de NLP (calqué sur le Workshop 5 :
BoW → LSTM → Word2Vec → attention + DistilBERT → déploiement Streamlit).
**Aide à la décision — ne remplace pas le jugement médical.** Données synthétiques uniquement.

Chaîne : récit libre en français → **extraction d'evidences** (présente / niée / non mentionnée) →
**différentiel calibré** (top-5) → **drapeaux rouges** (règles) → **sources citées** (Wikipédia FR) →
**abstention** → journal d'audit → application Streamlit. Domaine : **pneumologie et ORL** (15 pathologies DDXPlus, 40 evidences).

## Lancer l'application

Double-cliquez sur **`Lancer_MiniMedAssist.bat`** : il vérifie les fichiers nécessaires, démarre l'application
et ouvre le navigateur. Fermez la fenêtre noire pour l'arrêter. L'application n'est accessible que depuis ce PC
et fonctionne sans Internet. S'il manque un fichier, le lanceur le nomme et donne la commande qui le produit.

Vérifier sans lancer : `.\Lancer_MiniMedAssist.bat --verifier`

**Sur un autre PC**, le dépôt Git ne suffit pas : `.venv/`, `models/` et `data/raw/` n'y sont pas. Il faut recréer
l'environnement (étape 1 ci-dessous), copier `models/m2/bert_s42.pt`, `models/m3/pipeline.joblib`,
`data/raw/ddxplus/release_*.json` et `data/raw/wikipedia/`, puis télécharger une fois le modèle de base (environ 540 Mo) :
`.venv\Scripts\hf download distilbert-base-multilingual-cased`.

### Option : explication rédigée par un LLM local (Ollama)

Le bouton « Rédiger une explication » demande à un LLM local de reformuler le résultat affiché. Le LLM ne reçoit pas le
récit du patient et ne change ni le différentiel ni les alertes. Son texte est refusé s'il ajoute, oublie ou inverse un signe,
ou s'il ajoute un nombre, une maladie ou un traitement (contrôle par mots-clés : il réduit le risque sans l'éliminer).
L'application marche sans. Mesures : `eval/reports/llm_explication.md`.

1. Installer Ollama (https://ollama.com/download, environ 2 Go).
2. `ollama pull qwen3:4b-instruct` (2,5 Go, licence Apache 2.0). Ne pas prendre `qwen3:4b` : il écrit son raisonnement avant de répondre, même quand on le désactive. Autre modèle : variable d'environnement `MINIMEDASSIST_LLM`.

La documentation d'Ollama demande un pilote NVIDIA 551.61 ou plus récent ; avec le pilote 511.65 de ce PC, il utilise quand même la carte
graphique, via Vulkan (vérifié avec Ollama 0.40.25).

## Où lire les résultats (le cœur NLP)

| Quoi | Fichier |
|---|---|
| Notebook M2 : préparation des données, TF-IDF, Word2Vec, BiLSTM + attention, DistilBERT, résultats, erreurs | `notebooks/M2_extraction_NLP.ipynb` |
| Tableaux de l'extraction (validation, variantes vues, 30 récits manuels, bootstrap, confusion) | `eval/reports/m2_extraction.md` |
| De l'extraction au différentiel, calibration, abstention | `eval/reports/m3_pipeline.md` |
| Recherche de sources et intégrité des citations | `eval/reports/m3_retrieval.md` |
| Garde-fou : récits hors pneumologie/ORL | `eval/reports/m3_hors_domaine.md` |
| Drapeaux rouges | `eval/reports/m2_redflags.md` |
| Explication par LLM local (option) | `eval/reports/llm_explication.md` |
| Classifieur de M1 | `notebooks/M1_classifieur_calibre.ipynb`, `eval/reports/m1_validation.md` |
| Évaluation finale unique sur le test | `eval/reports/m4_test_final.md` |
| Rapport final et limites | `docs/RAPPORT_FINAL.md` |
| Relecture médicale : plan, fiche des règles, feuilles à l'aveugle, calcul d'accord | `docs/PLAN_RELECTURE_MEDICALE.md`, `docs/FICHE_REGLES_DRAPEAUX.md`, `data/manual/relecture/`, `eval/relecture_accord.py` |

## Reproduire

```powershell
# 1. Environnement (Python 3.12) — voir requirements.txt pour torch (build CUDA selon votre pilote)
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .

# 2. Données : DDXPlus (CC-BY) puis pages Wikipédia FR (CC BY-SA), licences dans data/SOURCES.md
.venv\Scripts\python -c "from pathlib import Path; from minimedassist.data.fetch import fetch_ddxplus, DDXPLUS_FILES; fetch_ddxplus(Path('data/raw/ddxplus'), list(DDXPLUS_FILES))"
.venv\Scripts\python -m minimedassist.data.ingest
.venv\Scripts\python -m minimedassist.data.features --freeze
.venv\Scripts\python -m minimedassist.sources.wikipedia

# 3. M1 puis M2 (un modèle à la fois ; graines 42, 43, 44 pour les modèles neuronaux)
.venv\Scripts\python eval\m1_baseline.py
.venv\Scripts\python eval\m2_extraction.py train rules
.venv\Scripts\python eval\m2_extraction.py train tfidf
.venv\Scripts\python eval\m2_extraction.py train w2v --seed 42
.venv\Scripts\python eval\m2_extraction.py train lstm --seed 42
.venv\Scripts\python eval\m2_extraction.py train bert --seed 42
.venv\Scripts\python eval\m2_extraction.py derive      # hybride = règles + DistilBERT
.venv\Scripts\python eval\m2_extraction.py report
.venv\Scripts\python eval\m2_redflags.py

# 4. M3 : pipeline, calibration, seuil d'abstention (validation), recherche de sources
.venv\Scripts\python eval\m3_pipeline.py
.venv\Scripts\python eval\m3_retrieval.py
.venv\Scripts\python eval\m3_hors_domaine.py

# 5. Notebooks, application, tests
.venv\Scripts\python notebooks\build_m2.py
.\Lancer_MiniMedAssist.bat
.venv\Scripts\python -m pytest -q
.venv\Scripts\ruff check .

# 6. M4 — UNE SEULE fois (lit le jeu de test ; le script refuse de tourner deux fois)
.venv\Scripts\python eval\m4_final.py
```

Conception : `docs/superpowers/specs/` · plans : `docs/superpowers/plans/` · règles : `CLAUDE.md`.
