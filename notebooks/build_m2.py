"""Construit et exécute notebooks/M2_extraction_NLP.ipynb (style Workshop 5).
Usage : python notebooks/build_m2.py   (après eval/m2_extraction.py, m3_pipeline.py)."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md
from nbformat.v4 import new_notebook

RACINE = Path(__file__).resolve().parents[1]
C = []

C.append(md("""# M2 — Extraire des evidences cliniques d'un récit en français (NLP)

**Tâche.** À partir d'un récit libre (« Homme de 58 ans… pas de fièvre… BPCO connue »), prédire pour chacune des **40 evidences** de pneumologie/ORL un état parmi **non mentionnée / présente / niée** (classification à 3 états par evidence, 40 × 3 sorties).

**Méthode (comme le Workshop 5)** : mêmes données et même découpage figé pour tous les modèles, des représentations de plus en plus riches (TF-IDF → Word2Vec → BiLSTM + attention → DistilBERT), une comparaison sur la **même** validation, plusieurs graines pour les modèles neuronaux, un test apparié (bootstrap) entre modèles, puis une analyse des erreurs.

**Garde-fous** : le jeu de test n'est jamais lu ici ; les récits d'entraînement sont **synthétiques** (fabriqués à partir de patients simulés DDXPlus) ; les 30 récits « manuels » et les listes de mots-clés ont été écrits par l'assistant, pas par un médecin."""))

C.append(code("""import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
DATA = ROOT / 'data' / 'processed'
M2 = ROOT / 'eval' / 'reports' / 'm2'
rapport = json.loads((ROOT / 'eval/reports/m2_extraction.json').read_text(encoding='utf-8'))
NOMS = {'rules': 'Règles (repère 0)', 'tfidf': 'TF-IDF + LogReg', 'w2v': 'Word2Vec moyen + LogReg',
        'lstm': 'BiLSTM + attention', 'bert': 'DistilBERT', 'hybride': 'Hybride règles + DistilBERT'}
plt.rcParams['figure.dpi'] = 90
warnings.filterwarnings('ignore')   # avertissements Keras sur les masques (le masque est passé explicitement)"""))

C.append(md("""## 1. Préparation des données

**Source** : patients synthétiques DDXPlus (licence CC-BY), domaine **pneumologie et ORL** (15 pathologies). On garde les **40 evidences binaires les plus fréquentes** sur le train. Pour chaque patient, un générateur fabrique **un récit en français** (graine fixe) :
- chaque evidence **présente** est écrite avec une variante tirée au hasard (« toux », « toux sèche », « quintes de toux »…), dans un cadre de phrase tiré au hasard (« Il présente… », « Consultation pour… ») ;
- 2 à 7 evidences **absentes** sont **niées** (« pas de fièvre », « sans toux ni fièvre », « ne rapporte aucun antécédent de… »), choisies selon leur prévalence ;
- 8 % des evidences présentes sont **omises** du texte : l'étiquette suit le texte (« non mentionnée ») ;
- bruit : une faute de frappe dans 15 % des récits, accents supprimés dans 8 % ;
- **~30 % des variantes lexicales et des cadres de phrase sont réservés** à la validation/au test : l'entraînement ne les voit jamais (mesure de la généralisation lexicale)."""))

C.append(code("""from minimedassist.data.features import load_frozen_evidences
from minimedassist.nlp.dataset import build_split

codes = load_frozen_evidences(DATA / 'evidences_frozen.json')
brut = json.loads((DATA / 'evidences_frozen.json').read_text(encoding='utf-8'))
libelle = {b['code']: b['libelle_fr'] for b in brut}
train, val = build_split('train', codes), build_split('val', codes)
val_vus = build_split('val', codes, mode='train')   # validation avec seulement des variantes vues
print(f'{len(codes)} evidences · train {len(train.textes)} récits · validation {len(val.textes)} récits')
for i in range(3):
    print(f'--- récit {i} ({train.pathologies[i]}, {train.ages[i]} ans, {train.sexes[i]})')
    print(train.textes[i])
    pres = [libelle[c] for c, e in zip(codes, train.etats[i]) if e == 1]
    nie = [libelle[c] for c, e in zip(codes, train.etats[i]) if e == 2]
    print('  PRÉSENTES :', pres[:5], '…' if len(pres) > 5 else '')
    print('  NIÉES     :', nie[:4], '…' if len(nie) > 4 else '')"""))

C.append(code("""rep = np.bincount(train.etats.ravel(), minlength=3) / train.etats.size
longueurs = [len(t.split()) for t in train.textes]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].bar(['non mentionnée', 'présente', 'niée'], rep, color=['#bbb', '#2a9d8f', '#e76f51'])
ax[0].set_title('Répartition des états (train, 40 × n cellules)')
ax[1].hist(longueurs, bins=30, color='#457b9d'); ax[1].set_title('Longueur des récits (mots)')
plt.tight_layout(); plt.show()
print('Part des cellules non nulles :', round(1 - rep[0], 3), '— il faut donc juger sur le F1 des mentions, pas sur l\\'exactitude.')
print('Longueur moyenne :', round(np.mean(longueurs), 1), 'mots ; max :', max(longueurs))"""))

C.append(md("""## 2. Le repère n°0 : des règles (mots-clés + portée de négation)

Aucun apprentissage : une liste de racines de mots par evidence et un déclencheur de négation (*pas, sans, aucun, ni, absence, nie, ne… pas*) dans les 6 mots précédents. C'est le point de comparaison de tous les modèles appris.
**Biais assumé :** ces mots-clés ont été écrits par la même personne que le générateur de récits ; le repère est donc probablement avantagé sur ce corpus simulé."""))

C.append(code("""from minimedassist.nlp.rules import RulesExtractor

regles = RulesExtractor(codes)
exemple = "Femme de 31 ans. Pas de fièvre ni de toux. Elle présente un essoufflement, un asthme connu. Ne fume pas."
for c, e in zip(codes, regles.predict([exemple])[0]):
    if e: print({1: 'présente', 2: 'niée'}[e], '→', libelle[c])"""))

C.append(md("""## 3. Représentations du texte (comme W2 → W5)

### 3.1 TF-IDF (mots, 1 à 3-grammes) + régression logistique, une par evidence
Le modèle regarde des **sacs de mots/groupes de mots** : il peut apprendre « pas de toux » comme motif, mais ne comprend ni la portée de la négation ni les synonymes inconnus."""))

C.append(code("""import joblib
tfidf = joblib.load(ROOT / 'models/m2/tfidf_s42.joblib')
vec = tfidf.vectoriseur_
print('Taille du vocabulaire TF-IDF :', len(vec.vocabulary_))
j = codes.index('E_201')   # toux
lr = tfidf.classifieur_.modeles_[j]
noms = np.array(vec.get_feature_names_out())
classes = list(lr.classes_)
for etat, nom in ((1, 'présente'), (2, 'niée')):
    coef = lr.coef_[classes.index(etat)]
    print(f'Motifs les plus associés à « toux {nom} » :', list(noms[np.argsort(-coef)[:8]]))"""))

C.append(md("""### 3.2 Word2Vec entraîné sur nos récits + **moyenne** des vecteurs
Chaque mot devient un vecteur de 100 dimensions (skip-gram, fenêtre 5) appris **uniquement sur les récits d'entraînement** ; le récit est la **moyenne** de ses mots. La moyenne perd l'ordre : « pas de toux » et « toux » deviennent presque identiques."""))

C.append(code("""w2v = joblib.load(ROOT / 'models/m2/w2v_s42.joblib').w2v_
for mot in ['toux', 'fièvre', 'asthme', 'pas']:
    print(mot, '→', [(m, round(s, 2)) for m, s in w2v.wv.most_similar(mot, topn=5)])
print('Taille du vocabulaire :', len(w2v.wv))"""))

C.append(md("""**Lecture.** Les voisins sont surtout des **fautes de frappe** du même mot (« congestoin », « myalgeis ») et des termes du même champ lexical : 789 mots seulement, un corpus généré à partir de gabarits. Ces embeddings captent la **co-occurrence** (« asthme » ~ « atopie », « allergies »), pas une sémantique riche — d'où des performances faibles une fois moyennés.

### 3.3 BiLSTM + attention (Keras)
Embeddings initialisés par ce Word2Vec → LSTM bidirectionnel → **attention additive** (comme la couche du Workshop 5 : un poids par mot, masque sur le remplissage) → couche dense → 40 × 3 sorties. Les poids d'attention montrent **sur quels mots** le modèle s'appuie."""))

C.append(code("""from minimedassist.nlp.lstm_attention import BiLSTMAttentionExtractor

lstm = BiLSTMAttentionExtractor.charger(codes, str(ROOT / 'models/m2/lstm_s42.npz'),
                                        str(ROOT / 'models/m2/lstm_s42_vocab.json'))
texte = "Homme de 58 ans. Il présente une toux grasse. Pas de fièvre ni de douleur. Fumeur quotidien."
poids = lstm.attention_weights([texte])[0]
fig, ax = plt.subplots(figsize=(10, 2.8))
ax.bar(range(len(poids)), [p for _, p in poids], color='#e9c46a')
ax.set_xticks(range(len(poids))); ax.set_xticklabels([t for t, _ in poids], rotation=70, fontsize=8)
ax.set_title("Poids d'attention par mot (une evidence ne les isole pas : c'est un résumé partagé)")
plt.tight_layout(); plt.show()"""))

C.append(md("""### 3.4 DistilBERT multilingue (PyTorch), affiné
`distilbert-base-multilingual-cased` : le texte est découpé en **sous-mots** (WordPiece), le jeton [CLS] alimente une couche linéaire 40 × 3. Les 91 M de paramètres du vocabulaire sont **gelés** (le GPU de 4 Go n'a ~2,5 Go libres) ; le transformeur (~43 M) est entraîné 3 époques (AdamW, 5e-5, précision mixte)."""))

C.append(code("""from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('distilbert-base-multilingual-cased')
print(tok.tokenize("Il n'a pas de fièvre ni de dyspnée.")[:20])
lg = [len(x) for x in tok(train.textes[:1500])['input_ids']]
print(f'Longueur en sous-mots : moyenne {np.mean(lg):.0f}, max {max(lg)} ; part tronquée à 256 : {np.mean(np.array(lg) > 256):.1%}')"""))

C.append(md("""## 4. Résultats sur la validation

Métrique principale : **F1 des mentions** (l'état prédit doit être exact et non nul, polarité comprise). L'exactitude brute serait trompeuse : 72 % des cellules sont « non mentionnée ». Les modèles neuronaux et Word2Vec sont moyennés sur 3 graines (± écart-type)."""))

C.append(code("""def table(jeu):
    lignes = []
    for n, r in rapport['resultats'].items():
        j = r[jeu]
        f = lambda m: f"{j[m]['moyenne']:.3f}" + (f" ± {j[m]['ecart_type']:.3f}" if j[m]['ecart_type'] > 0 else '')
        lignes.append({'modèle': NOMS[n], 'graines': r['seeds'], 'F1 mentions': f('f1_mentions'),
                       'F1 détection': f('f1_detection'), 'F1 présente': f('f1_presente'), 'F1 niée': f('f1_niee')})
    return pd.DataFrame(lignes).set_index('modèle')
print('Validation (toutes les variantes de formulation)'); display(table('val'))"""))

C.append(code("""fig, ax = plt.subplots(figsize=(9, 3.6))
noms = list(rapport['resultats'])
w = 0.27
for k, (jeu, lab, col) in enumerate([('val_vus', 'validation, variantes vues', '#2a9d8f'),
                                      ('val', 'validation, toutes variantes', '#457b9d'),
                                      ('manuel', '30 récits manuels', '#e76f51')]):
    ax.bar(np.arange(len(noms)) + (k - 1) * w, [rapport['resultats'][n][jeu]['f1_mentions']['moyenne'] for n in noms], w, label=lab, color=col)
ax.set_xticks(range(len(noms))); ax.set_xticklabels([NOMS[n].replace(' + ', '\\n+ ') for n in noms], fontsize=8)
ax.set_ylabel('F1 des mentions'); ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.set_title('Généralisation : même modèle, trois jeux de plus en plus éloignés')
plt.tight_layout(); plt.show()"""))

C.append(code("""print('Récits écrits à la main (30 récits, hors génération)'); display(table('manuel'))
print('Validation limitée aux variantes vues à l\\'entraînement'); display(table('val_vus'))"""))

C.append(md("""**Lecture.** Trois enseignements à vérifier dans les tableaux ci-dessus :
1. sur les formulations **vues** à l'entraînement, les modèles appris (TF-IDF, DistilBERT) sont presque parfaits ; leur score chute dès qu'on réintroduit les **variantes réservées** — c'est un problème de **vocabulaire inconnu**, pas de négation ;
2. Word2Vec **moyen** est nettement derrière : la moyenne efface l'ordre des mots, donc la négation ;
3. les **règles** restent robustes, mais leurs mots-clés ont été écrits par l'auteur du générateur : cet avantage est en partie un artefact (voir limites)."""))

C.append(code("""t = rapport['bootstrap_meilleur_moins_autre_val']
print('Meilleur sur la validation :', NOMS[rapport['meilleur_sur_validation']])
display(pd.DataFrame({NOMS[n]: {'différence F1': round(v['diff'], 3), 'IC95 bas': round(v['ic95'][0], 3),
                                'IC95 haut': round(v['ic95'][1], 3), 'p': round(v['p'], 3)} for n, v in t.items()}).T)"""))

C.append(code("""conf = np.array(rapport['confusion_meilleur_val'])
fig, ax = plt.subplots(figsize=(4.2, 3.6))
ax.imshow(np.log10(conf + 1), cmap='Blues')
for i in range(3):
    for j in range(3):
        ax.text(j, i, conf[i, j], ha='center', va='center', fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels(rapport['etats'], rotation=30, fontsize=8)
ax.set_yticks(range(3)); ax.set_yticklabels(rapport['etats'], fontsize=8)
ax.set_xlabel('prédit'); ax.set_ylabel('vrai'); ax.set_title('Confusion — ' + NOMS[rapport['meilleur_sur_validation']], fontsize=9)
plt.tight_layout(); plt.show()
pd.DataFrame({NOMS[n]: {'symptômes': r['par_type_val']['symptome'][0], 'antécédents': r['par_type_val']['antecedent'][0]}
              for n, r in rapport['resultats'].items()}).T.round(3)"""))

C.append(md("""## 5. Analyse d'erreurs sur les récits écrits à la main

On regarde ce que chaque modèle rate sur des phrases **qu'il n'a jamais vues** (30 récits rédigés librement)."""))

C.append(code("""manuel = json.loads((ROOT / 'data/manual/narratives_manuelles.json').read_text(encoding='utf-8'))['recits']
vrai = np.zeros((len(manuel), len(codes)), dtype=int)
for i, r in enumerate(manuel):
    for c in r['presentes']: vrai[i, codes.index(c)] = 1
    for c in r['niees']: vrai[i, codes.index(c)] = 2
for nom in ('bert', 'tfidf'):
    p = np.load(M2 / f'preds_{nom}_s42.npz')['manuel']
    print(f'=== {NOMS[nom]} : erreurs sur 3 récits')
    for i in range(0, 12, 4):
        manq = [libelle[c][:45] for c, v, q in zip(codes, vrai[i], p[i]) if v != 0 and q != v]
        faux = [libelle[c][:45] for c, v, q in zip(codes, vrai[i], p[i]) if q != 0 and q != v]
        print(f"{manuel[i]['id']} : {manuel[i]['texte'][:110]}…")
        print('   manqué ou mal orienté :', manq[:4], '| en trop :', faux[:3])"""))

C.append(md("""## 6. De l'extraction au différentiel (M3) : ce que coûtent les erreurs d'extraction

Le différentiel (régression logistique, M1) est appris sur les **vraies** evidences, puis appliqué aux evidences **extraites**. On compare la qualité du top-1 selon l'extracteur ; la température et le **seuil d'abstention** sont choisis sur la validation, avec une cible de précision fixée à l'avance."""))

C.append(code("""m3 = json.loads((ROOT / 'eval/reports/m3_pipeline.json').read_text(encoding='utf-8'))
lignes = {'Vraies evidences (plafond M1)': m3['evidences_vraies'],
          'Étiquettes des récits (omissions perdues)': m3['etiquettes_des_recits']}
lignes.update({f'Extraites par {NOMS[n]}': v for n, v in m3['extracteurs'].items()})
display(pd.DataFrame(lignes).T[['top1', 'top3', 'ece', 'brier']].round(3))
d = m3['deploye']
print(f"Extracteur déployé (meilleur F1 val) : {NOMS[d['extracteur']]} ; température {d['temperature']:.2f}")
print(f"ECE {d['avant_calibration']['ece']:.4f} → {d['apres_calibration']['ece']:.4f} après calibration")
a = d['abstention']
print(f"Abstention : cible de précision {a['precision_cible']} ; seuil {a['seuil']:.3f} ; couverture {a['couverture']:.1%} ; précision {a['precision']}")
courbe = pd.DataFrame(d['courbe'])
ax = courbe.plot(x='couverture', y='precision', figsize=(5, 3.2), legend=False, marker='.')
ax.axhline(a['precision_cible'], ls='--', c='gray'); ax.set_ylabel('exactitude top-1 sur les cas répondus'); ax.set_title('Courbe couverture / précision (validation)')
plt.show()"""))

C.append(md("""## 7. Drapeaux rouges (règles déterministes)"""))

C.append(code("""rf = json.loads((ROOT / 'eval/reports/m2_redflags.json').read_text(encoding='utf-8'))
print('Cas :', rf['n'])
print(f"Rappel sur les urgences : {rf['rappel_urgences']:.2f} ; fausses alertes sur cas bénins : {rf['taux_fausses_alertes_benins']:.2f} ; ambigus signalés : {rf['ambigus_signales_prudemment']:.2f}")
print('Attention : une règle a été corrigée après un premier échec sur ce même jeu ; ces chiffres sont optimistes.')"""))

C.append(md("""## 8. Ce qu'on retient — et ce qu'on ne peut pas affirmer

**Retenu (mesuré ci-dessus)**
- Le choix de **représentation** compte plus que celui du classifieur : la moyenne de Word2Vec perd la négation ; TF-IDF et DistilBERT apprennent les formulations vues mais **généralisent mal aux variantes inconnues** ; les règles, sans apprentissage, restent stables.
- Les erreurs d'extraction se **propagent** au différentiel (voir M3) : l'écart entre « vraies evidences » et « evidences extraites » est le coût réel du texte libre.
- L'abstention fixée sur la validation permet de trouver un compromis couverture/précision explicite ; mais si la couverture affichée vaut 100 %, la précision sans abstention dépasse déjà la cible : sur ces données simulées faciles, l'abstention n'écarte alors aucun cas et son utilité **n'est pas démontrée** ici.

**Non affirmable**
- Aucune performance clinique : récits **synthétiques**, patients **simulés**, domaine restreint.
- Le repère « règles » est **avantagé** (mots-clés et récits manuels écrits par la même personne que le générateur) : il ne prouve pas qu'un lexique simple suffit sur de vrais comptes rendus.
- Les 30 récits manuels et les cas de drapeaux rouges sont **écrits par l'assistant**, pas par un médecin ; les règles de drapeaux rouges sont pédagogiques et à valider médicalement.
- Le jeu de **test** n'a pas été utilisé ; une seule évaluation finale aura lieu (M4)."""))

nb = new_notebook(cells=C)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
chemin = RACINE / "notebooks" / "M2_extraction_NLP.ipynb"
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(RACINE / "notebooks")}}).execute()
nbformat.write(nb, chemin)
print("notebook écrit :", chemin)
