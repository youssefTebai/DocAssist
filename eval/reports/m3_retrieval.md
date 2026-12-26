# M3 — recherche de sources (Wikipédia FR, BM25), validation

Échantillon : 600 patients de validation (graine 42), vraies evidences en entrée.

- hit@1 de page (requête = evidences présentes) : **0.232**
- hit@3 de page : **0.485**
- Diagnostics de tête avec ≥ 1 argument sourcé : **0.972**
- Phrases citées retrouvées mot pour mot dans leur passage : 1516 / 1516

| Pathologie | hit@1 de page |
|---|---|
| Acute COPD exacerbation / infection | 0.41 |
| Acute laryngitis | 0.00 |
| Acute otitis media | 0.00 |
| Acute pulmonary edema | 0.15 |
| Allergic sinusitis | 0.04 |
| Bronchiectasis | 1.00 |
| Bronchitis | 0.00 |
| Bronchospasm / acute asthma exacerbation | 0.52 |
| Chronic rhinosinusitis | 0.00 |
| Epiglottitis | 0.76 |
| Influenza | 0.47 |
| Pneumonia | 0.00 |
| Pulmonary embolism | 1.00 |
| URTI | 0.01 |
| Viral pharyngitis | 0.00 |

Lecture : le hit@k de page est volontairement exigeant (la requête n'utilise que les evidences, sans nom de maladie) et il est **faible** : BM25 sur Wikipédia ne sait pas retrouver la maladie à partir des signes. Le pipeline ne s'en sert pas pour diagnostiquer : la page est imposée par le différentiel, et BM25 ne sert qu'à retrouver, DANS cette page, une phrase qui mentionne le signe. Les mesures qui engagent le pipeline sont la couverture et l'intégrité des citations. Wikipédia reste une encyclopédie, pas une recommandation clinique.
