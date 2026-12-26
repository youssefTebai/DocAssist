"""Génère data/manual/drapeaux_rouges_cas.json (cas rédigés par l'assistant, à relire)."""
import json
from pathlib import Path

URG = [
 ("Homme de 62 ans, BPCO, très essoufflé, lèvres bleues, ne peut plus finir ses phrases, saturation à 82 %.", ["RF01_DETRESSE_RESPIRATOIRE"]),
 ("Femme de 30 ans, cyanose des lèvres et tirage sus-sternal depuis ce matin.", ["RF01_DETRESSE_RESPIRATOIRE"]),
 ("Patient de 55 ans, crache du sang rouge vif depuis deux jours, amaigri.", ["RF02_HEMOPTYSIE"]),
 ("Hémoptysie de moyenne abondance chez un fumeur de 60 ans.", ["RF02_HEMOPTYSIE"]),
 ("Femme de 45 ans, essoufflement brutal et douleur thoracique, opérée de la hanche il y a deux semaines.", ["RF03_EMBOLIE_SUSPECTE"]),
 ("Homme de 50 ans, douleur thoracique et essoufflement soudain après un vol de 11 heures, mollet gonflé.", ["RF03_EMBOLIE_SUSPECTE"]),
 ("Enfant de 4 ans, fièvre à 39,5, bave abondante, refuse d'avaler, voix étouffée, assis penché en avant.", ["RF04_EPIGLOTTITE"]),
 ("Patiente de 29 ans, fièvre, impossibilité d'avaler sa salive, voix étouffée.", ["RF04_EPIGLOTTITE"]),
 ("Nourrisson avec toux aboyante la nuit, stridor à l'inspiration et tirage.", ["RF05_STRIDOR", "RF01_DETRESSE_RESPIRATOIRE"]),
 ("Enfant de 3 ans avec un stridor au repos.", ["RF05_STRIDOR"]),
 ("Homme de 78 ans, orthopnée, dort assis depuis trois jours, expectoration mousseuse rosée.", ["RF06_OAP"]),
 ("Patient insuffisant cardiaque, essoufflement, crachats mousseux et orthopnée.", ["RF06_OAP"]),
 ("Femme de 71 ans, perte de connaissance à domicile, essoufflée.", ["RF07_SYNCOPE_DYSPNEE"]),
 ("Syncope avec douleur thoracique chez un homme de 58 ans.", ["RF07_SYNCOPE_DYSPNEE"]),
 ("Patient de 80 ans, confus, désorienté, tension très basse, fièvre, toux.", ["RF08_SIGNES_DE_GRAVITE"]),
 ("Femme de 68 ans, marbrures aux genoux, hypotension, pneumonie connue.", ["RF08_SIGNES_DE_GRAVITE"]),
 ("Nourrisson de 5 semaines, fièvre à 38,4, boit moins bien.", ["RF09_NOURRISSON_FEBRILE"]),
 ("Nourrisson de 3 jours, température à 38.", ["RF09_NOURRISSON_FEBRILE"]),
 ("Asthmatique de 25 ans, crise depuis six heures, ne peut pas finir ses phrases, aucune amélioration après le salbutamol.", ["RF10_ASTHME_GRAVE", "RF01_DETRESSE_RESPIRATOIRE"]),
 ("Patiente de 40 ans, asthme connu, la ventoline sans effet depuis hier soir.", ["RF10_ASTHME_GRAVE"]),
 ("Homme de 66 ans, hémoptysie, essoufflement brutal, jambe gonflée.", ["RF02_HEMOPTYSIE", "RF03_EMBOLIE_SUSPECTE"]),
]
BENINS = [
 "Homme de 35 ans, nez bouché, mal de gorge léger, apyrétique.",
 "Pas d'hémoptysie. Pas de détresse respiratoire. Toux sèche depuis trois jours.",
 "Il ne présente ni cyanose ni tirage ni stridor.",
 "Femme de 25 ans, angine, fièvre à 38,5, ne présente pas d'impossibilité d'avaler, voix normale.",
 "Essoufflement chronique à l'effort chez un fumeur, BPCO connue, saturation à 94 %.",
 "Nourrisson de 8 mois, fièvre à 38,5, rhinite.",
 "Enfant de 6 ans, toux, sifflements, asthme connu, bien soulagé par la ventoline.",
 "Femme de 50 ans, douleur thoracique musculaire à la palpation, pas d'essoufflement brutal, pas de jambe gonflée.",
 "Patient de 70 ans, aucune perte de connaissance, pas de syncope, toux productive.",
 "Homme de 44 ans, pas de confusion, pas de marbrures, tension normale, pneumonie non grave.",
 "Voyage en avion il y a une semaine, rhume banal sans essoufflement.",
 "Asthmatique stable, sans gêne, aucune crise récente.",
 "Contrôle d'un nourrisson de 2 mois, bien portant, apyrétique.",
 "Fièvre à 39 depuis deux jours chez un adulte de 30 ans, courbatures, toux sèche.",
]
AMBIGUS = [
 ("Pas sûr qu'il ait craché du sang, à vérifier.", ["RF02_HEMOPTYSIE"]),
 ("Difficile à dire s'il y a un tirage chez cet enfant.", ["RF01_DETRESSE_RESPIRATOIRE"]),
]
cas = [{"id": f"U{i+1:02d}", "type": "urgence", "texte": t, "attendus": a} for i, (t, a) in enumerate(URG)]
cas += [{"id": f"B{i+1:02d}", "type": "benin", "texte": t, "attendus": []} for i, t in enumerate(BENINS)]
cas += [{"id": f"A{i+1:02d}", "type": "ambigu", "texte": t, "attendus": a} for i, (t, a) in enumerate(AMBIGUS)]
Path(__file__).with_name("drapeaux_rouges_cas.json").write_text(json.dumps(
    {"avertissement": "Cas rédigés par l'assistant (pas par un médecin), à relire. Règles à faire valider par un médecin.",
     "cas": cas}, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(cas), "cas")
