# M3 — extraction → différentiel → abstention (validation)

Différentiel appris sur les vraies evidences (C = 100.0) puis appliqué aux evidences extraites.

| Entrée du différentiel | Top-1 | Top-3 | ECE | Brier |
|---|---|---|---|---|
| Vraies evidences (M1) | 0.995 | 1.000 | 0.001 | 0.008 |
| Étiquettes des récits (evidences omises perdues) | 0.984 | 1.000 | 0.007 | 0.024 |
| Extraites par rules | 0.979 | 1.000 | 0.009 | 0.034 |
| Extraites par tfidf | 0.880 | 0.982 | 0.078 | 0.198 |
| Extraites par w2v | 0.607 | 0.839 | 0.325 | 0.703 |
| Extraites par lstm | 0.842 | 0.964 | 0.119 | 0.273 |
| Extraites par bert | 0.945 | 0.994 | 0.035 | 0.092 |
| Extraites par hybride | 0.979 | 1.000 | 0.010 | 0.034 |

## Extracteur déployé (meilleur F1 sur la validation) : **hybride**

- Température (ajustée sur la validation) : 1.485 ; ECE 0.0097 → 0.0036 ; Brier 0.0337 → 0.0329
- Cible de précision (fixée à l'avance) : 0.95
- Seuil d'abstention : 0.335 ; couverture 1.000 ; précision 0.9786666666666667
