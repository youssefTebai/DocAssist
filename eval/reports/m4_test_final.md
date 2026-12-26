# M4 — évaluation finale unique sur le jeu de test

Test : 3000 patients simulés (graine 42), jamais utilisés avant ce script. Extracteur, température (1.485) et seuil (0.335) fixés sur la validation.

| Entrée du différentiel | Top-1 | Top-3 | ECE | Brier |
|---|---|---|---|---|
| Vraies evidences | 0.994 | 1.000 | 0.003 | 0.009 |
| Extraites par rules (F1 extraction 0.966) | 0.976 | 0.998 | 0.012 | 0.039 |
| Extraites par tfidf (F1 extraction 0.837) | 0.878 | 0.977 | 0.079 | 0.199 |
| Extraites par w2v (F1 extraction 0.583) | 0.626 | 0.848 | 0.308 | 0.670 |
| Extraites par lstm (F1 extraction 0.794) | 0.841 | 0.961 | 0.119 | 0.266 |
| Extraites par bert (F1 extraction 0.914) | 0.944 | 0.990 | 0.036 | 0.092 |
| Extraites par hybride (F1 extraction 0.971) | 0.977 | 0.998 | 0.012 | 0.037 |

## Pipeline déployé (hybride, calibré, avec abstention)

- Top-1 / Top-3 / ECE / Brier : 0.977 / 0.998 / 0.0085 / 0.0357
- Couverture au seuil de validation : 99.9% (4 abstentions)
- Précision sur les cas répondus : 0.977 (IC95 % bootstrap 0.972 – 0.983)
