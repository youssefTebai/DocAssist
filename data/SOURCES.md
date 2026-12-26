# Sources de données et licences

Règle : la licence de chaque source est vérifiée et consignée ici **avant** toute ingestion.

| Source | URL | Licence | Vérifiée le | Statut |
|---|---|---|---|---|
| DDXPlus (patients synthétiques) | https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374 | **CC-BY** (README figshare : « released under the CC-BY licence » ; la version n'est pas précisée dans le README, le rapport indique CC BY 4.0). Attribution obligatoire : Fansi Tchango et al., « DDXPlus: A New Dataset For Automatic Medical Diagnosis », 2022 (arXiv 2205.09148) | 2026-12-16 | README + 3 fichiers téléchargés (md5 vérifiés) ; échantillon ré-ingéré le 2026-12-18 : 20 000 patients, domaine **pneumologie et ORL** (15 pathologies), 40 evidences gelées, depuis release_validate_patients.zip |
| Wikipédia FR (une page par pathologie, via l'API publique `fr.wikipedia.org/w/api.php`) | https://fr.wikipedia.org (15 pages, liste et identifiants de révision dans `data/raw/wikipedia/index.json`) | **CC BY-SA 4.0** (texte de Wikipédia ; attribution = titre + URL + révision ; partage dans les mêmes conditions pour les extraits redistribués). Consultée sur https://fr.wikipedia.org/wiki/Wikip%C3%A9dia:Citation_et_r%C3%A9utilisation_du_contenu_de_Wikip%C3%A9dia | 2026-12-18 | Approuvée par l'étudiant le 2026-12-18 ; récupérée après cette entrée |

## Modèle de langage optionnel (explication, `src/minimedassist/llm.py`)

| Élément | Source | Taille | Licence | Vérifiée le | Statut |
|---|---|---|---|---|---|
| Qwen3 4B (`qwen3:4b`) | https://ollama.com/library/qwen3 | 2,50 Go | **Apache 2.0** (texte joint au modèle dans le registre Ollama) | 2026-12-22 | Approuvé par l'étudiant et téléchargé le 2026-12-22 ; inutilisable ici (raisonnement impossible à désactiver) ; supprimé le 2026-12-24 |
| Qwen3 4B Instruct (`qwen3:4b-instruct`) | https://ollama.com/library/qwen3 | 2,50 Go | **Apache 2.0** (texte joint au modèle dans le registre Ollama) | 2026-12-22 | Approuvé par l'étudiant et téléchargé le 2026-12-22 ; **modèle utilisé** |
| Ollama (logiciel qui exécute le modèle) | https://ollama.com/download | installeur d'environ 2 Go | **MIT** (fichier LICENSE du dépôt ollama/ollama) | 2026-12-22 | Approuvé par l'étudiant ; version 0.40.25 installée le 2026-12-22 (signature Ollama Inc. vérifiée) |

## Notes sur DDXPlus (tirées du README)
- Patients **synthétiques**, « meant for research purposes ». Le README déconseille d'entraîner et déployer un modèle sans évaluation rigoureuse.
- Jeu construit pour les **soins aigus**, biaisé vers des pathologies à forte mortalité/morbidité ; différentiel limité à un petit sous-ensemble de maladies. À rappeler dans le rapport.
- Libellés français présents : `question_fr` (evidences) et `cond-name-fr` (pathologies).
- Types d'evidences : `B` binaire, `C` catégorielle, `M` multi-choix ; format patient `nom_@_valeur` pour C/M.

## Notes sur Wikipédia FR
- Encyclopédie générale, **pas** une recommandation clinique : suffisant pour démontrer la chaîne retrieval + citation, insuffisant pour un usage médical réel (à remplacer par HAS, sociétés savantes, etc.). À rappeler dans le rapport.
- Chaque passage cité porte : id de page, titre, identifiant de révision (version) et URL.
- Les extraits ne sont pas versionnés dans git (`data/raw/` ignoré) ; le script de récupération est reproductible mais le contenu de Wikipédia évolue : la révision enregistrée fait foi.
