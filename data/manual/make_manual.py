"""Génère data/manual/narratives_manuelles.json (30 récits rédigés par l'assistant, à relire)."""
import json
from pathlib import Path

REGLES = (
    "Règles d'étiquetage : un code est 'présente' si le récit l'affirme, 'niée' si le récit le "
    "nie explicitement, sinon 'non mentionnée'. 'Toux grasse/productive' => E_201 + E_77. "
    "Les cas ambigus ont été évités. Récits rédigés par l'assistant (pas par un médecin) : "
    "moins indépendants du générateur qu'un corpus humain ; à relire par l'étudiant."
)
R = [
 ("Homme de 58 ans, fumeur d'un paquet par jour depuis trente ans. Il consulte pour une toux grasse avec des crachats jaunâtres depuis une semaine et un essoufflement à l'effort. Pas de fièvre. BPCO connue. Aucune hémoptysie.",
  ["E_79","E_201","E_77","E_66","E_123"], ["E_91","E_45"]),
 ("Femme de 24 ans, mal de gorge intense depuis deux jours avec fièvre à 38,5 et frissons. Elle travaille en crèche. Ni toux ni nez qui coule.",
  ["E_97","E_91","E_94","E_49"], ["E_201","E_181"]),
 ("Enfant de 4 ans amené par sa mère : toux rauque, voix éraillée depuis hier soir, un peu de fièvre. Il va à la garderie, ses vaccins sont à jour. Il ne présente pas de gêne respiratoire.",
  ["E_201","E_212","E_91","E_49","E_209"], ["E_66"]),
 ("Patient de 72 ans, insuffisant cardiaque connu et hypertendu. Dyspnée croissante depuis une semaine, œdèmes des chevilles, toux sèche. Il n'a pas de fièvre et ne fume pas.",
  ["E_106","E_104","E_66","E_151","E_201"], ["E_91","E_79"]),
 ("Femme de 31 ans, asthmatique connue, sa mère aussi. Gêne respiratoire avec sifflements, surtout la nuit, depuis trois jours après un rhume. Apyrétique.",
  ["E_124","E_87","E_66","E_214","E_219","E_116"], ["E_91"]),
 ("Jeune homme de 19 ans, douleur thoracique vive à droite, majorée par l'inspiration profonde, d'apparition brutale, avec essoufflement. Pas de toux, pas de fièvre.",
  ["E_220","E_66","E_53"], ["E_201","E_91"]),
 ("Femme de 45 ans, opérée du genou il y a trois semaines. Douleur du mollet puis essoufflement brutal et crachats sanglants. Absence de fièvre.",
  ["E_196","E_53","E_66","E_45"], ["E_91"]),
 ("Homme de 35 ans, nez bouché avec écoulement clair depuis trois jours, mal de gorge léger, courbatures. Sa fille a le même rhume. Pas de fièvre, pas de toux.",
  ["E_181","E_97","E_144","E_41"], ["E_91","E_201"]),
 ("Patiente de 66 ans, toux avec expectoration verdâtre depuis quatre jours, frissons, sueurs, fièvre à 39,2. Douleur à droite quand elle inspire. Très fatiguée, alitée depuis hier. Pas de sang dans les crachats.",
  ["E_201","E_77","E_94","E_50","E_91","E_220","E_175","E_88"], ["E_45"]),
 ("Enfant de 2 ans, fièvre à 39, nez qui coule depuis trois jours, pleure en se tenant l'oreille droite. Il est en crèche et vit avec ses parents et ses deux frères. Pas de toux.",
  ["E_91","E_181","E_53","E_49","E_48"], ["E_201"]),
 ("Homme de 50 ans, voix enrouée depuis une semaine, gorge irritée, toux sèche. Il fume tous les jours et boit de l'alcool de façon excessive. Pas de fièvre ni de difficulté respiratoire.",
  ["E_212","E_97","E_201","E_79","E_78"], ["E_91","E_66"]),
 ("Femme de 28 ans, terrain allergique connu. Nez qui coule clair, éternuements, démangeaisons, comme chaque printemps. Pas de fièvre, pas de toux, gorge normale sans douleur.",
  ["E_226","E_181"], ["E_91","E_201","E_97"]),
 ("Patient de 80 ans, essoufflement aigu, sueurs profuses, toux. Hypertendu et insuffisant cardiaque connu. Il ne fait pas de fièvre.",
  ["E_66","E_50","E_201","E_104","E_106"], ["E_91"]),
 ("Fille de 9 ans, toux sèche et sifflements depuis ce soir. Son père est asthmatique et elle a déjà fait des crises d'asthme. Ses vaccins sont à jour. Elle n'a pas de fièvre.",
  ["E_201","E_214","E_87","E_124","E_209"], ["E_91"]),
 ("Homme de 63 ans, BPCO sévère. Aggravation de la dyspnée, toux avec crachats purulents plus abondants que d'habitude, sifflements. Il fume encore vingt cigarettes par jour. Pas de fièvre.",
  ["E_123","E_66","E_201","E_77","E_214","E_79"], ["E_91"]),
 ("Femme de 38 ans, immunodéprimée sous chimiothérapie. Fièvre à 38,8, toux, essoufflement, grande fatigue, frissons. Elle ne crache pas de sang.",
  ["E_227","E_91","E_201","E_66","E_175","E_94"], ["E_45"]),
 ("Garçon de 7 ans, nez bouché et écoulement purulent depuis douze jours, douleur au niveau du visage, toux nocturne. Il a eu un rhume il y a une semaine. Pas de fièvre.",
  ["E_181","E_53","E_201","E_116"], ["E_91"]),
 ("Femme de 55 ans, reflux gastro-œsophagien connu, toux sèche chronique, voix rauque le matin. Non fumeuse, pas d'essoufflement, pas de fièvre.",
  ["E_125","E_201","E_212"], ["E_79","E_66","E_91"]),
 ("Homme de 41 ans, fièvre brutale à 40, douleurs musculaires diffuses, toux sèche, fatigue intense, cloué au lit. Plusieurs collègues sont grippés. Pas de mal de gorge ni de nez qui coule.",
  ["E_91","E_144","E_201","E_175","E_88","E_41"], ["E_97","E_181"]),
 ("Nourrisson de 8 mois, toux et nez qui coule, refuse le biberon, fièvre modérée. Son frère aîné est enrhumé. Il vit avec ses parents et deux frères et sœurs.",
  ["E_201","E_181","E_161","E_91","E_41","E_48"], []),
 ("Patiente de 29 ans, grande fatigue, mal de gorge très intense avec impossibilité d'avaler, voix étouffée, fièvre élevée, gêne respiratoire. Pas de toux.",
  ["E_175","E_97","E_212","E_91","E_66"], ["E_201"]),
 ("Homme de 47 ans, toux depuis trois mois, parfois du sang dans les crachats, perte d'appétit, sueurs, fatigue. Il fume tous les jours. Pas de fièvre.",
  ["E_201","E_45","E_161","E_50","E_175","E_79"], ["E_91"]),
 ("Femme de 71 ans, a perdu connaissance à son domicile. Essoufflée, douleur à la poitrine. Opérée de la hanche il y a deux semaines. Ni toux ni fièvre.",
  ["E_159","E_66","E_53","E_196"], ["E_201","E_91"]),
 ("Patient de 33 ans, exposé à la fumée de cigarette à domicile. Toux productive chronique avec crachats abondants au réveil, infections pulmonaires à répétition, a déjà eu une pneumonie. Aucune hémoptysie, pas de fièvre.",
  ["E_222","E_201","E_77","E_118"], ["E_45","E_91"]),
 ("Jeune femme de 22 ans, mal de gorge avec fièvre modérée. Vit en colocation à cinq, en plein centre d'une grande ville. Elle ne tousse pas et n'a pas le nez bouché.",
  ["E_97","E_91","E_48","E_207"], ["E_201","E_181"]),
 ("Homme de 60 ans, essoufflement chronique avec sifflements, fume un paquet par jour, a déjà eu une pneumonie. Il n'est pas asthmatique.",
  ["E_66","E_214","E_79","E_118"], ["E_124"]),
 ("Femme de 49 ans sous corticoïdes au long cours, immunodéprimée. Plaques rouges sur le torse, fièvre, toux, courbatures. Pas d'enflure.",
  ["E_227","E_129","E_91","E_201","E_144"], ["E_151"]),
 ("Garçon de 12 ans, toux sèche irritative depuis deux semaines avec des quintes surtout la nuit, bon état général. Allergies connues aux acariens, mère asthmatique. Pas de fièvre.",
  ["E_201","E_219","E_226","E_87"], ["E_91"]),
 ("Homme de 54 ans, douleur thoracique et essoufflement brutal, jambe gonflée et rouge, après un vol de dix heures la veille. Pas de fièvre, il ne tousse pas.",
  ["E_53","E_66","E_151"], ["E_91","E_201"]),
 ("Femme de 36 ans, nez bouché permanent depuis des mois, douleur frontale. Ni fièvre ni toux. Elle ne fume pas.",
  ["E_181","E_53"], ["E_91","E_201","E_79"]),
]
sortie = {"avertissement": REGLES, "recits": [
    {"id": f"M{i+1:02d}", "texte": t, "presentes": p, "niees": n} for i, (t, p, n) in enumerate(R)]}
Path(__file__).with_name("narratives_manuelles.json").write_text(
    json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(R), "récits écrits")
