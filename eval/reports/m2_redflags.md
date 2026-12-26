# M2 — drapeaux rouges (règles déterministes)

Cas : 21 urgences, 14 bénins/niés, 2 ambigus (écrits à la main par l'assistant ; règles à valider par un médecin).

- Rappel sur les urgences (toutes les règles attendues déclenchées) : **1.00**
- Résultat exact (ni manque ni alerte en trop) : 1.00
- Fausses alertes sur les cas bénins : **0.00**
- Cas ambigus signalés prudemment : 1.00

Première passe (avant correction d'une règle) : rappel 0,95 ; l'échec U05 (opération « de la hanche il y a… ») a conduit à élargir un motif : les chiffres ci-dessous sont donc optimistes, les règles ayant été ajustées sur ce même jeu.

## Échecs

Aucun.

## Élargissement de RF03 (24/12/2026)

Ajout : douleur à l'inspiration + essoufflement + facteur de risque. Récits où RF03 se déclenche :

| Jeu | Récits | Avant | Après |
|---|---|---|---|
| Validation, embolies | 206 | 7 | 62 |
| Validation, autres maladies | 2794 | 3 | 19 |
| Récits manuels | 30 | 2 | 2 |
| Récits hors domaine | 24 | 0 | 0 |
