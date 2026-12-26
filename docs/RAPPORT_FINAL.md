# Mini-MedAssist — rapport final

*Projet de cours de NLP. Aide à la décision pour **médecins** ; ne remplace pas le jugement médical.
Toutes les données sont synthétiques. Chaque chiffre ci-dessous vient d'un script de `eval/` (voir « Reproduire » dans le README).*

## 1. Problème et périmètre
À partir d'un récit clinique en français, le système (1) extrait les evidences cliniques avec leur polarité,
(2) propose un différentiel calibré sur 15 pathologies de **pneumologie et ORL**, (3) signale des drapeaux rouges par règles,
(4) cite des passages de Wikipédia FR, (5) s'abstient quand la confiance est insuffisante. Le médecin décide.

## 2. Données et préparation (partie NLP)
- **Patients** : DDXPlus (synthétique, CC-BY), 20 000 patients tirés au hasard (graine 42), stratifiés, figés en 14 000 / 3 000 / 3 000 (empreintes sha256) ; **le test est verrouillé** dans le code (`load_split("test", final_evaluation=True)`).
- **Evidences** : les 40 binaires les plus fréquentes sur le train (symptômes et antécédents).
- **Récits** : générés en français par un générateur à gabarits (lexique de variantes, cadres de phrase, négations « pas de / sans / aucun / ni… ni / nie », omissions 8 %, fautes de frappe 15 %, accents supprimés 8 %). **~30 % des variantes lexicales sont réservées** à la validation/test pour mesurer la généralisation. Étiquette = 3 états par evidence : non mentionnée / présente / niée (l'étiquette suit le texte).
- **30 récits écrits à la main** (hors générateur) pour mesurer l'écart avec le réel.
- **Métrique principale** : F1 des mentions (état exact et non nul) ; l'exactitude brute est trompeuse (72,5 % des cellules sont « non mentionnée »).

## 3. Modèles comparés (mêmes données, même validation)
| Modèle | Représentation | F1 mentions, validation | F1, 30 récits manuels |
|---|---|---|---|
| Règles (repère 0) | mots-clés + portée de négation | 0,965 | 0,962 |
| TF-IDF + LogReg | 1–3-grammes | 0,836 | 0,509 |
| Word2Vec + moyenne + LogReg | W2V entraîné sur nos récits | 0,573 ± 0,003 | 0,248 ± 0,007 |
| BiLSTM + attention (Keras) | embeddings init. W2V, attention additive masquée | 0,771 ± 0,015 | 0,466 ± 0,045 |
| DistilBERT multilingue (PyTorch) | sous-mots, embeddings gelés, 3 époques | 0,912 ± 0,002 | 0,697 ± 0,042 |
| **Hybride** règles + DistilBERT | règles prioritaires, BERT complète | **0,972 ± 0,001** | 0,964 ± 0,001 |

(Neuronaux : 3 graines, moyenne ± écart-type. Détails, F1 par état, par type, bootstrap apparié, confusion : `eval/reports/m2_extraction.md`.)

**Ce que montrent les résultats**
1. La **représentation** domine : la moyenne de Word2Vec efface l'ordre, donc la négation (F1 « niée » 0,44).
2. TF-IDF et DistilBERT sont quasi parfaits sur les formulations **vues** à l'entraînement (0,979 et 0,995) mais chutent sur les variantes **réservées** : le problème est le vocabulaire inconnu, pas la négation. Sur les 30 récits manuels l'écart est encore plus net.
3. Les règles battent chaque modèle appris pris seul. **Biais assumé** : lexique et récits manuels écrits par la même personne que le générateur ; l'avantage est en partie un artefact.
4. L'hybride est le meilleur sur la validation (écart avec les règles +0,006, IC95 % [+0,006 ; +0,007] sur le bootstrap des documents), choisi **sur la validation seulement**.

## 4. Du texte au différentiel (M3)
Différentiel (régression logistique, C = 100) appris sur les vraies evidences, appliqué aux evidences extraites (`eval/reports/m3_pipeline.md`).
Sur la validation : vraies evidences top-1 0,995 ; extraites par l'hybride 0,979 ; par DistilBERT seul 0,945 ; par Word2Vec 0,607. **Le coût réel du texte libre est la différence entre ces lignes.**
Calibration : température 1,485 (ECE 0,0097 → 0,0036). Abstention : cible de précision 0,95 fixée avant les résultats ; seuil 0,335 choisi sur la validation.

**Garde-fou de domaine (ajouté le 22/12/2026, `eval/reports/m3_hors_domaine.md`).** Au premier essai libre, un récit de douleurs urinaires a reçu « otite moyenne, 95 % » : le classifieur ne connaît que 15 pathologies et en désigne toujours une. Le système exige désormais au moins un signe respiratoire ou ORL présent dans le texte, sinon il s'abstient. Cas hors domaine recevant un diagnostic : 13/24 → 0/24 ; récits manuels répondus : 30/30 → 30/30 ; validation : couverture 1,000 → 0,937, précision 0,979 → 0,981. Cas et liste de signes écrits par la même IA : résultat optimiste.

## 5. Sources et citations
Pages Wikipédia FR (CC BY-SA 4.0), une par pathologie, découpées en passages ; BM25 maison **restreint à la page de la pathologie proposée** ; seul un passage réellement cité (phrase mot pour mot) peut fonder un argument. Mesures (`eval/reports/m3_retrieval.md`) : 97,2 % des diagnostics de tête ont ≥ 1 argument sourcé ; 1 516 / 1 516 phrases citées retrouvées mot pour mot. (98,7 % avant le 22/12/2026 : les phrases disant le signe rare ou absent, comme « La douleur est rare », ne comptent plus comme arguments.) À l'inverse, le hit@1 de page à partir des seuls signes est **faible** (0,232 ; hit@3 0,485) : BM25 ne retrouve pas la maladie à partir des symptômes — le pipeline ne s'en sert pas pour diagnostiquer.

## 6. Drapeaux rouges
10 règles déterministes testées (détresse respiratoire, hémoptysie, embolie, asthme grave…). Jeu de 37 cas : rappel 1,00 sur 21 urgences, 0 fausse alerte sur 14 cas bénins/niés, 2 cas ambigus signalés avec prudence. **Chiffres optimistes** : une règle a été corrigée après un premier échec (rappel 0,95) sur ce même jeu.

**Élargissement de RF03, embolie (24/12/2026).** Un essai libre dans l'application a montré une embolie proposée à 100 % sans aucun drapeau rouge : le jeu de 37 cas ne contenait pas cette formulation. La règle accepte désormais « douleur à l'inspiration + essoufflement + facteur de risque ». Sur les récits de validation, elle se déclenche sur 62 embolies sur 206 (7 avant) et sur 19 des 2 794 autres récits (3 avant ; les 16 nouveaux sont des pneumonies). Elle reste donc très incomplète : **l'absence de drapeau rouge ne rassure pas**.

**Défaut connu, non corrigé : la négation déborde après une virgule.** « Pas de fièvre, détresse respiratoire » ne déclenche aucune alerte, car le « pas » porte sur les six mots suivants.

### 6 bis. Explication par un LLM local (option, ajoutée les 22 et 24/12/2026)
Un LLM local (`qwen3:4b-instruct`, 4 milliards de paramètres, exécuté par Ollama) reformule le résultat **après** le calcul. Il ne pose aucun diagnostic, ne reçoit ni le récit ni les drapeaux rouges, et son texte n'est affiché que s'il passe un contrôle automatique. Mesures (`eval/reports/llm_explication.md`) :

| Étape | Récits | Acceptés | Textes faux parmi les acceptés |
|---|---|---|---|
| Signes donnés sous forme de questions DDXPlus | 30 manuels | 26 / 30 | **au moins 2** : signes présents déclarés absents |
| Signes donnés en affirmations, contrôle des oublis et inversions | 28 de validation, jamais vus (1er tirage) | 24 / 28 | 0 (les 4 refus étaient de fausses alertes) |
| Fausse alerte corrigée | 29 de validation, jamais vus (2e tirage) | 29 / 29 | 0 |

**Le taux d'acceptation seul était trompeur** : c'est la relecture des textes qui a montré les deux erreurs (« perdu conscience ? non » pour un signe présent). Erreur vue aussi : « OAP » développé en « obstruction artérielle pulmonaire ». Le contrôle exige donc le nom exact. Le prix de cette sûreté : le texte final recopie presque mot à mot les faits, et un simple gabarit donnerait un résultat voisin. L'apport du LLM est ici une démonstration d'encadrement, pas un gain mesuré. Relecture faite par l'assistant, pas par un médecin. La première ligne correspond à une version intermédiaire, non conservée dans le dépôt ; la deuxième se reproduit au commit `48fb0eb`.

## 7. Évaluation finale unique (test, M4)
`eval/m4_final.py` (une seule exécution ; il refuse de rejouer), 3 000 patients de test, choix fixés sur la validation (`eval/reports/m4_test_final.md`) :

| Entrée du différentiel | Top-1 | Top-3 | ECE | Brier |
|---|---|---|---|---|
| Vraies evidences | 0,994 | 1,000 | 0,003 | 0,009 |
| Extraites par les règles (F1 extraction 0,966) | 0,976 | 0,998 | 0,012 | 0,039 |
| Extraites par DistilBERT (0,914) | 0,944 | 0,990 | 0,036 | 0,092 |
| **Pipeline déployé (hybride, calibré)** | **0,977** | **0,998** | **0,0085** | **0,0357** |

Au seuil de validation : couverture 99,9 % (4 abstentions), précision sur les cas répondus 0,977 (IC95 % bootstrap 0,972–0,983). **Ces chiffres datent d'avant le garde-fou de domaine (§4)** ; le test, à usage unique, n'a pas été rejoué. Les résultats du test sont cohérents avec ceux de la validation (pas de dérive visible).

## 8. Limites et honnêteté
- **Aucune performance clinique.** Patients et récits sont simulés ; DDXPlus porte un biais « soins aigus » et un domaine restreint (15 pathologies, 40 evidences) ; un différentiel top-1 à 0,98 reflète surtout que le jeu simulé est facile.
- **Récits générés par gabarits** : le F1 sur la validation générée ne se transfère pas aux vrais comptes rendus ; sur les 30 récits manuels (hors générateur) les modèles appris s'effondrent (0,25–0,70) alors que les règles et l'hybride restent à ≈ 0,96 — mais ces récits et les mots-clés sont écrits par la même source (l'assistant), pas par un médecin.
- **Non relu par un médecin** : les 30 récits manuels, leurs étiquettes, la liste de mots-clés, les 37 cas de drapeaux rouges et les règles correspondantes sont à valider médicalement ; les règles de drapeaux rouges sont pédagogiques.
- **Abstention** : sur ces données faciles, la précision sans abstention (≈ 0,98) dépasse déjà la cible (0,95) ; le seuil n'écarte presque aucun cas. L'utilité de ce **seuil** n'est donc pas démontrée ici ; c'est le garde-fou de domaine (§4) qui arrête les récits hors sujet. Un récit hors domaine qui mentionne une toux le franchit encore.
- **Wikipédia n'est pas une recommandation clinique** ; les pages « Bronchite » (95 mots) et « Épiglottite » (175 mots) sont très courtes.
- **DistilBERT** : embeddings de mots gelés (GPU 4 Go), 3 époques, troncature à 256 sous-mots (1,5 % des récits tronqués) : un affinage complet ferait probablement mieux ; BiLSTM et Word2Vec ne sont pas réglés finement.
- **Hybride** conçu après avoir vu les résultats de validation séparés (choix sur la validation, pas sur le test).
- Process : `build_split(mode=…)` et son test ont été écrits après l'implémentation (pas d'échec observé avant).

## 9. Fiche modèle (pipeline déployé)
Usage prévu : démonstration pédagogique pour médecins. Hors périmètre : patients, vraies données, décision automatique. Entrée : récit en français, âge, sexe. Sortie : drapeaux rouges, top-5 calibré avec arguments sourcés, questions utiles, ou abstention. Journal d'audit JSONL (empreinte SHA-256 du texte, pas de texte brut).
