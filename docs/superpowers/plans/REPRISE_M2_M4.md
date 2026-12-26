# Reprise M2–M4 (état au 2026-12-18)

M0 et M1 : terminés (branche `m0-m1-fondations`, 82 tests verts). M2–M4 : **non commencés** (branche `m2-m4-extraction` créée, vide).

## Décisions de l'étudiant (à ne pas redemander)
- Domaine unique : **Pneumologie et ORL**, 15 pathologies (noms DDXPlus) : URTI, Viral pharyngitis, Pulmonary embolism, Influenza, Bronchitis, Pneumonia, Acute otitis media, Acute laryngitis, Chronic rhinosinusitis, Acute pulmonary edema, Bronchiectasis, Epiglottitis, Bronchospasm / acute asthma exacerbation, Allergic sinusitis, Acute COPD exacerbation / infection (~54 000 patients disponibles).
- Environ **40 evidences** (top 40 par support sur le train), à regeler puis refaire M1 et le notebook.
- Accordés : torch CUDA (RTX 3050), tensorflow-cpu, transformers<5, gensim, rank_bm25, streamlit, distilbert-base-multilingual-cased (~540 Mo) ; Wikipédia FR (une page par pathologie, CC BY-SA, à consigner dans data/SOURCES.md).
- Récits manuels (30) et urgences (~20 + bénins) : rédigés par l'assistant, à relire par l'étudiant, à dire dans le rapport.

## Étapes restantes
T12 ingest(pathologies=…) + select_evidences(top_n=40) + refaire M1 · T13 installations · T14 générateur de récits FR (30 % de variantes réservées à val/test ; test généré seulement en M4) · T15 récits/urgences manuels · T16–T17 extracteurs (règles, TF-IDF, Word2Vec, BiLSTM+attention, DistilBERT) · T18 évaluation M2 + notebook · T19 drapeaux rouges · T20 sources + BM25 · T21 abstention, pipeline, audit · T22 Streamlit · T23 évaluation finale unique sur le test + rapport.
Rappel : aucune installation ni téléchargement hors de ce qui est accordé ci-dessus ; test lu une seule fois (`final_evaluation=True`).
