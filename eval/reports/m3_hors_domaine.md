# M3 — garde-fou de domaine

Le système répond seulement si un signe respiratoire ou ORL est présent dans le texte.

| Mesure | Sans garde-fou | Avec garde-fou |
|---|---|---|
| Cas hors domaine (24) recevant un diagnostic (à éviter) | 13 | 0 |
| Cas courts du domaine (12) recevant une réponse | 10 | 10 |
| Récits manuels (30) recevant une réponse | 30 | 30 |
| Validation (3000) : couverture | 1.000 | 0.937 |
| Validation : précision des réponses | 0.979 | 0.981 |

Abstentions du garde-fou sur la validation, par pathologie : Acute pulmonary edema 42, Acute otitis media 38, Viral pharyngitis 24, Chronic rhinosinusitis 22, Acute laryngitis 18, Pulmonary embolism 18, Epiglottitis 10, Allergic sinusitis 8, Influenza 4, Bronchiectasis 2, URTI 2, Pneumonia 1.

Limites : cas courts et liste de signes écrits par la même IA (résultat optimiste), non relus par un médecin ; un récit hors domaine qui mentionne une toux passe le garde-fou ; l'évaluation finale M4 a été faite AVANT ce garde-fou et n'a pas été refaite (jeu de test à usage unique).

## Hors domaine, encore une réponse

Aucun.

## Du domaine, arrêtés à tort

Aucun.
