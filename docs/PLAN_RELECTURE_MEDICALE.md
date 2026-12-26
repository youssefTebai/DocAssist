# Plan de relecture médicale — Mini-MedAssist

**But.** Faire valider par un médecin (idéalement pneumologue ou ORL, à défaut généraliste) tout ce qui a été écrit par l'assistant et non par un clinicien, puis mesurer ce que cela change. Durée estimée : **2 à 3 h de médecin**, en 2 séances.

**Principe.** Le médecin travaille d'abord **à l'aveugle** (il ne voit pas les étiquettes de l'assistant), pour qu'on mesure un accord réel et non une approbation de politesse.

## 1. Ce qui doit être relu (inventaire)

| Lot | Contenu | Volume | Fichier | Priorité |
|---|---|---|---|---|
| A | Cas de drapeaux rouges (urgences, bénins/niés, ambigus) | 37 cas | `data/manual/drapeaux_rouges_cas.json` | **1 – sécurité** |
| B | Règles de drapeaux rouges | 10 règles (RF01 détresse respiratoire … RF10 asthme grave) | `src/minimedassist/redflags.py` | **1 – sécurité** |
| C | Récits manuels et leurs étiquettes (présente / niée / non mentionnée) | 30 récits | `data/manual/narratives_manuelles.json` | 2 |
| D | Choix des 40 evidences et leur libellé français (19 antécédents, 21 symptômes) | 40 evidences | `data/processed/evidences_frozen.json` | 3 |
| E | Mots-clés de l'extracteur à règles (un motif par evidence) | 40 motifs | `src/minimedassist/nlp/rules.py` (`MOTS_CLES`) | 3 |
| F | Termes de recherche des sources (un terme par evidence) | 40 termes | `src/minimedassist/sources/queries.py` | 4 |
| G | Pages Wikipédia retenues par pathologie (adéquation, pages très courtes) | 15 pages | `data/raw/wikipedia/index.json` | 4 |

Hors périmètre de la relecture : les patients DDXPlus eux-mêmes (synthétiques, publiés avec leur article) et les récits générés par gabarits (artificiels par construction).

## 2. Séance 1 (≈ 1 h 30) — sécurité : lots A et B

**A. Cas de drapeaux rouges (à l'aveugle).** Fournir au médecin les 37 textes **sans** la colonne « attendu ». Pour chaque cas, il note : `urgence` / `bénin` / `ambigu` + une ligne de justification. On calcule ensuite l'accord avec l'assistant (taux d'accord brut, kappa de Cohen) et on liste chaque désaccord.
- Un désaccord « urgence ↔ bénin » est un défaut de sécurité : à traiter en premier.
- Demander aussi : « quels cas urgents manquent ? » (situations cliniques fréquentes non couvertes).

**B. Règles.** Montrer les 10 règles en langage clair (nom, déclencheur, exemples), pas le code. Pour chacune : (1) l'alerte est-elle justifiée ? (2) le déclencheur est-il trop large (fausses alertes) ou trop étroit (urgence ratée) ? (3) la formulation du message au médecin est-elle acceptable ? (4) y a-t-il un contexte (âge, grossesse, immunodépression) qui change la conduite ? Décision par règle : `garder` / `modifier` / `supprimer`.
- Rappeler que le système **suggère** ; l'absence de drapeau ne rassure jamais (message déjà affiché).

## 3. Séance 2 (≈ 1 h 30) — étiquettes et lexique : lots C à G

**C. Récits manuels (à l'aveugle).** Le médecin reçoit les 30 récits et la liste des 40 evidences ; pour chaque récit il coche, par evidence, `présente` / `niée` / `non mentionnée` (≈ 1 400 cellules : se limiter aux evidences que le récit mentionne ou nie sert aussi, mais la grille complète donne l'accord exact). Calcul : accord et kappa par état, liste des divergences. Cas à examiner : la règle d'étiquetage « toux grasse/productive ⇒ toux + expectoration », les formulations ambiguës (« pas vraiment de fièvre », « fumeur sevré »), les antécédents familiaux.
- Option réaliste si le temps manque : 15 récits sur 30 (tirés au hasard, graine 42).

**D. Evidences.** Les 40 evidences sont-elles cliniquement pertinentes pour un différentiel pneumo/ORL ? Libellés ambigus ? Signes importants absents (liste courte à noter pour le rapport, sans changer le modèle).

**E–F. Mots-clés et termes.** Relire les motifs par evidence : synonymes courants oubliés (« crachats », « gêne respiratoire », « oppression »), abréviations de dossier (BPCO, IDM, TVP), formes négatives usuelles dans les comptes rendus réels. Résultat attendu : une liste de synonymes/abréviations à ajouter.

**G. Sources.** Pour chaque pathologie : la page Wikipédia est-elle un support acceptable pour une explication (oui / non / à remplacer par une recommandation officielle) ? Signaler les pages trop courtes (Bronchite, Épiglottite).

## 4. Enregistrement des réponses

Une feuille par lot (CSV ou tableur), colonnes : `id`, `réponse du médecin`, `commentaire`, `gravité` (`sécurité` / `qualité` / `confort`). Nom du relecteur, date, spécialité et ancienneté **consignés** dans `data/SOURCES.md` (pas de donnée patient réelle, rien à anonymiser). Garder les feuilles brutes dans `data/manual/relecture/` ; ne jamais écraser les fichiers d'origine.

## 5. Après la relecture : ce qu'on fait des réponses

1. **Corrections de sécurité d'abord** (lots A et B) : tests écrits et vus en échec avant toute modification de règle (TDD, comme le reste du projet), puis `pytest` et `ruff` verts.
2. **Étiquettes des récits** : le jeu corrigé devient `narratives_manuelles` v2 ; les divergences restent documentées.
3. **Mots-clés** : ajout des synonymes ; réentraînement non nécessaire pour les règles, ré-évaluation de tous les modèles sur les 30 récits corrigés.
4. **Rapport** : remplacer les mentions « non relu par un médecin » par le résultat réel (accord, kappa, nombre de corrections, identité du relecteur).

### Règle d'honnêteté sur le jeu de test
Le jeu de test a déjà été consommé (`eval/reports/m4_test_final.md`). Après toute modification des mots-clés ou des étiquettes :
- ne **pas** relancer l'évaluation finale sur le même test pour « améliorer » le résultat ;
- mesurer sur la **validation** et sur les 30 récits corrigés, en indiquant qu'ils ont servi à corriger ;
- si un nouveau chiffre « final » est souhaité, il faut un **nouveau jeu de test** figé avec une autre graine et une seule évaluation, annoncée à l'avance.

## 6. Critères de réussite

- 0 désaccord « urgence ↔ bénin » non résolu sur les lots A et B.
- Accord (kappa) sur les récits manuels rapporté tel quel, **même s'il est bas** ; un kappa < 0,6 signifie que le guide d'étiquetage est à revoir, pas que le médecin a tort.
- Chaque règle de drapeau rouge a une décision (`garder` / `modifier` / `supprimer`) et un relecteur nommé.
- Le rapport final indique ce qui a été relu, par qui, et ce qui ne l'a pas été.

## 7. Matériel prêt (généré par `eval/relecture_export.py`)

À remettre au médecin — dossier `data/manual/relecture/a_donner/` :
- `A_cas.csv` : 37 cas, ordre mélangé, identifiants neutres (A01…A37), colonne `reponse` à remplir (`urgence` / `benin` / `ambigu`) ;
- `C_recits.csv` (30 récits) et `C_grille.csv` (1 200 cases : 30 récits × 40 questions, réponse `p` / `n` / `0`) ;
- `LISEZMOI.txt` : consignes ; et la fiche `docs/FICHE_REGLES_DRAPEAUX.md` (10 règles en langage clair, deux écarts repérés puis corrigés le 19/12/2026 avec tests : RF05 et RF09 ; le médecin confirme ou ajuste les seuils).

**À ne pas montrer avant la relecture** : `data/manual/relecture/cle/` (étiquettes de l'assistant).

Une fois les feuilles remplies (même nom, dossier `data/manual/relecture/remplies/`) :

```powershell
.venv\Scripts\python eval\relecture_accord.py
```

→ `eval/reports/relecture_accord.md` : accord brut et kappa (lots A et C), divergences, **urgences du médecin non détectées par le système**, fausses alertes, cas ambigus. Une feuille incomplète ou une réponse hors liste est refusée avec les identifiants fautifs (jamais le texte).
