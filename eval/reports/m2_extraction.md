# M2 — extraction d'evidences (3 états par evidence)

Train 14000 récits · validation 3000 · récits manuels 30 (test non lu). Métrique principale : F1 des mentions (état exact et non nul).

## Validation générée (toutes variantes)

| Modèle | F1 mentions | F1 détection | F1 présente | F1 niée | Doc exact |
|---|---|---|---|---|---|
| Règles (repère 0) (n=1) | 0.965 | 0.978 | 0.976 | 0.950 | 0.546 |
| TF-IDF + LogReg (n=1) | 0.836 | 0.874 | 0.849 | 0.817 | 0.065 |
| Word2Vec moyen + LogReg (n=3) | 0.573 ± 0.003 | 0.714 ± 0.005 | 0.671 ± 0.003 | 0.442 ± 0.004 | 0.004 ± 0.001 |
| BiLSTM + attention (n=3) | 0.771 ± 0.015 | 0.832 ± 0.016 | 0.835 ± 0.006 | 0.670 ± 0.034 | 0.033 ± 0.007 |
| DistilBERT multilingue (n=3) | 0.912 ± 0.002 | 0.932 ± 0.001 | 0.924 ± 0.001 | 0.892 ± 0.003 | 0.192 ± 0.010 |
| Hybride règles + DistilBERT (n=3) | 0.972 ± 0.001 | 0.985 ± 0.001 | 0.980 ± 0.001 | 0.961 ± 0.000 | 0.624 ± 0.006 |

## Validation générée (variantes vues à l'entraînement)

| Modèle | F1 mentions | F1 détection | F1 présente | F1 niée | Doc exact |
|---|---|---|---|---|---|
| Règles (repère 0) (n=1) | 0.961 | 0.976 | 0.971 | 0.947 | 0.517 |
| TF-IDF + LogReg (n=1) | 0.979 | 0.995 | 0.983 | 0.974 | 0.764 |
| Word2Vec moyen + LogReg (n=3) | 0.758 ± 0.002 | 0.863 ± 0.001 | 0.824 ± 0.002 | 0.648 ± 0.001 | 0.025 ± 0.001 |
| BiLSTM + attention (n=3) | 0.888 ± 0.012 | 0.922 ± 0.012 | 0.937 ± 0.005 | 0.806 ± 0.028 | 0.171 ± 0.041 |
| DistilBERT multilingue (n=3) | 0.995 ± 0.001 | 0.997 ± 0.000 | 0.995 ± 0.001 | 0.995 ± 0.001 | 0.950 ± 0.008 |
| Hybride règles + DistilBERT (n=3) | 0.973 ± 0.000 | 0.988 ± 0.000 | 0.979 ± 0.000 | 0.966 ± 0.000 | 0.649 ± 0.002 |

## 30 récits rédigés à la main

| Modèle | F1 mentions | F1 détection | F1 présente | F1 niée | Doc exact |
|---|---|---|---|---|---|
| Règles (repère 0) (n=1) | 0.962 | 0.962 | 0.960 | 0.967 | 0.667 |
| TF-IDF + LogReg (n=1) | 0.509 | 0.711 | 0.418 | 0.655 | 0.000 |
| Word2Vec moyen + LogReg (n=3) | 0.248 ± 0.007 | 0.479 ± 0.007 | 0.266 ± 0.012 | 0.230 ± 0.003 | 0.000 |
| BiLSTM + attention (n=3) | 0.466 ± 0.045 | 0.642 ± 0.053 | 0.540 ± 0.033 | 0.293 ± 0.118 | 0.000 |
| DistilBERT multilingue (n=3) | 0.697 ± 0.042 | 0.856 ± 0.013 | 0.692 ± 0.049 | 0.706 ± 0.030 | 0.044 ± 0.031 |
| Hybride règles + DistilBERT (n=3) | 0.964 ± 0.001 | 0.964 ± 0.001 | 0.960 | 0.975 ± 0.005 | 0.689 ± 0.016 |

## Symptômes vs antécédents (F1 mentions, validation)

| Modèle | Symptômes | Antécédents |
|---|---|---|
| Règles (repère 0) | 0.972 | 0.954 |
| TF-IDF + LogReg | 0.848 | 0.817 |
| Word2Vec moyen + LogReg | 0.576 | 0.569 |
| BiLSTM + attention | 0.773 | 0.768 |
| DistilBERT multilingue | 0.901 | 0.927 |
| Hybride règles + DistilBERT | 0.973 | 0.971 |

## Meilleur sur la validation : Hybride règles + DistilBERT

Bootstrap apparié (500 rééchantillonnages, validation) : F1(meilleur) − F1(autre).

| Autre modèle | Différence | IC95 % | p |
|---|---|---|---|
| Règles (repère 0) | +0.006 | [+0.006 ; +0.007] | 0.000 |
| TF-IDF + LogReg | +0.136 | [+0.132 ; +0.140] | 0.000 |
| Word2Vec moyen + LogReg | +0.395 | [+0.389 ; +0.400] | 0.000 |
| BiLSTM + attention | +0.179 | [+0.175 ; +0.183] | 0.000 |
| DistilBERT multilingue | +0.061 | [+0.058 ; +0.063] | 0.000 |

### Confusion du meilleur modèle (lignes = vrai, colonnes = prédit)

| vrai \ prédit | non mentionnée | présente | niée |
|---|---|---|---|
| non mentionnée | 86053 | 381 | 418 |
| présente | 32 | 19269 | 280 |
| niée | 237 | 142 | 13188 |

### Evidences les plus difficiles (validation, F1 des mentions)

- Règles (repère 0) : E_220 (0.71), E_124 (0.79), E_125 (0.87), E_87 (0.87), E_118 (0.89)
- TF-IDF + LogReg : E_78 (0.72), E_124 (0.75), E_226 (0.75), E_125 (0.77), E_196 (0.77)
- Word2Vec moyen + LogReg : E_214 (0.36), E_78 (0.37), E_175 (0.37), E_87 (0.38), E_159 (0.39)
- BiLSTM + attention : E_159 (0.42), E_88 (0.51), E_175 (0.51), E_214 (0.57), E_161 (0.58)
- DistilBERT multilingue : E_196 (0.78), E_88 (0.81), E_222 (0.81), E_50 (0.81), E_77 (0.81)
- Hybride règles + DistilBERT : E_220 (0.87), E_118 (0.89), E_49 (0.91), E_87 (0.92), E_124 (0.92)
