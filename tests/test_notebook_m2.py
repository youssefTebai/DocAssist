import json
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]


def test_notebook_m2_execute_sans_erreur_et_sans_chiffre_fige():
    nb = json.loads((RACINE / "notebooks" / "M2_extraction_NLP.ipynb").read_text(encoding="utf-8"))
    codes = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c["execution_count"] for c in codes), "cellule non exécutée"
    erreurs = [o for c in codes for o in c["outputs"] if o["output_type"] == "error"]
    assert not erreurs
    rapport = json.loads((RACINE / "eval/reports/m2_extraction.json").read_text(encoding="utf-8"))
    best = rapport["resultats"][rapport["meilleur_sur_validation"]]["val"]["f1_mentions"]
    meilleur = best["moyenne"]
    texte = " ".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    # aucun F1 écrit en dur dans le texte : les chiffres viennent des rapports
    assert f"{meilleur:.3f}" not in texte
