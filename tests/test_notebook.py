from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "M1_classifieur_calibre.ipynb"

pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "processed" / "split_manifest.json").exists()
    or not (ROOT / "eval" / "reports" / "m1_validation.json").exists(),
    reason="données ingérées (data/processed) et rapport M1 requis",
)


def test_notebook_m1_s_execute_sans_erreur():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    chemin = {"metadata": {"path": str(NOTEBOOK.parent)}}
    NotebookClient(nb, timeout=300, resources=chemin).execute()
    sorties = "".join(
        str(sortie.get("text", ""))
        for cellule in nb.cells
        if cellule.cell_type == "code"
        for sortie in cellule.get("outputs", [])
    )
    assert "verrouillé" in sorties  # la cellule du test verrouillé s'est bien exécutée
