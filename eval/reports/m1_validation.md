# M1 — résultats sur la validation

Patients : train 14000, val 3000, test 3000 (non lu) · pathologies : 15 · evidences : 40 · C retenu : 100.0

| Modèle | Top-1 | Top-3 | Top-5 | ECE | Brier |
|---|---|---|---|---|---|
| A priori des classes | 0.159 | 0.380 | 0.511 | 0.000 | 0.913 |
| Régression logistique | 0.995 | 1.000 | 1.000 | 0.001 | 0.008 |

## Calibration par température (validation croisée à 2 plis)

ECE 0.0029 → 0.0032 · Brier 0.0081 → 0.0081 · température finale 1.042

## Exactitude top-1 par pathologie

| Groupe | Exactitude | n |
|---|---|---|
| Acute COPD exacerbation / infection | 1.000 | 115 |
| Acute laryngitis | 0.995 | 188 |
| Acute otitis media | 1.000 | 192 |
| Acute pulmonary edema | 0.993 | 138 |
| Allergic sinusitis | 1.000 | 118 |
| Bronchiectasis | 1.000 | 128 |
| Bronchitis | 1.000 | 196 |
| Bronchospasm / acute asthma exacerbation | 1.000 | 122 |
| Chronic rhinosinusitis | 1.000 | 150 |
| Epiglottitis | 0.976 | 124 |
| Influenza | 0.995 | 198 |
| Pneumonia | 1.000 | 192 |
| Pulmonary embolism | 1.000 | 206 |
| URTI | 0.998 | 478 |
| Viral pharyngitis | 0.982 | 455 |

## Par sexe

| Groupe | Exactitude | n |
|---|---|---|
| F | 0.996 | 1510 |
| M | 0.994 | 1490 |

## Par tranche d'âge

| Groupe | Exactitude | n |
|---|---|---|
| 18-39 | 0.994 | 964 |
| 40-64 | 0.995 | 1002 |
| <18 | 0.998 | 596 |
| >=65 | 0.993 | 438 |

## Limites

- Données synthétiques DDXPlus : ces chiffres ne sont pas une performance clinique.
- Le modèle reçoit d'emblée toutes les evidences binaires ; les evidences catégorielles et à choix multiples (en moyenne 11.2 par patient) sont écartées.
- C et la température sont choisis sur la validation : ces chiffres sont légèrement optimistes. Le jeu de test n'a pas été lu.
- Petits effectifs par pathologie en validation (minimum 115) : les exactitudes par pathologie ont de larges marges d'erreur.
