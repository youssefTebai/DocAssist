"""Métriques d'extraction (3 états par evidence) et bootstrap apparié entre modèles.

États : 0 non mentionnée, 1 présente, 2 niée. Une mention est « correcte » si l'état prédit
est l'état vrai ET non nul (polarité comprise) ; `f1_detection` ignore la polarité.
"""

import numpy as np


def f1_from_counts(tp: float, fp: float, fn: float) -> float:
    den = 2 * tp + fp + fn
    return 0.0 if den == 0 else float(2 * tp / den)


def per_doc_counts(y_true: np.ndarray, y_pred: np.ndarray):
    tp = ((y_pred == y_true) & (y_true != 0)).sum(axis=1)
    fp = ((y_pred != 0) & (y_pred != y_true)).sum(axis=1)
    fn = ((y_true != 0) & (y_pred != y_true)).sum(axis=1)
    return tp, fp, fn


def _f1_etat(y_true, y_pred, etat: int) -> float:
    tp = ((y_true == etat) & (y_pred == etat)).sum()
    fp = ((y_pred == etat) & (y_true != etat)).sum()
    fn = ((y_true == etat) & (y_pred != etat)).sum()
    return f1_from_counts(tp, fp, fn)


def _f1_mentions(y_true, y_pred) -> float:
    tp, fp, fn = per_doc_counts(y_true, y_pred)
    return f1_from_counts(tp.sum(), fp.sum(), fn.sum())


def extraction_report(
    y_true: np.ndarray, y_pred: np.ndarray, codes: list[str], types: dict[str, str]
) -> dict:
    if y_true.shape != y_pred.shape or y_true.shape[1] != len(codes):
        raise ValueError("forme incohérente entre vérité, prédiction et liste d'evidences")
    detection = _f1_mentions((y_true != 0).astype(np.int8), (y_pred != 0).astype(np.int8))
    par_type = {}
    for t in sorted(set(types.values())):
        idx = [i for i, c in enumerate(codes) if types.get(c) == t]
        par_type[t] = {
            "f1_mentions": _f1_mentions(y_true[:, idx], y_pred[:, idx]),
            "f1_presente": _f1_etat(y_true[:, idx], y_pred[:, idx], 1),
            "f1_niee": _f1_etat(y_true[:, idx], y_pred[:, idx], 2),
        }
    par_evidence = {c: _f1_mentions(y_true[:, [i]], y_pred[:, [i]]) for i, c in enumerate(codes)}
    return {
        "f1_mentions": _f1_mentions(y_true, y_pred),
        "f1_detection": detection,
        "f1_presente": _f1_etat(y_true, y_pred, 1),
        "f1_niee": _f1_etat(y_true, y_pred, 2),
        "exact_match_doc": float((y_true == y_pred).all(axis=1).mean()),
        "par_type": par_type,
        "par_evidence": par_evidence,
    }


def paired_bootstrap(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, *, n_boot: int = 1000, seed: int = 0
) -> dict:
    """Bootstrap apparié sur les documents : différence de F1 des mentions (A - B)."""
    ca = np.stack(per_doc_counts(y_true, pred_a), axis=1).astype(float)
    cb = np.stack(per_doc_counts(y_true, pred_b), axis=1).astype(float)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        sa, sb = ca[idx].sum(axis=0), cb[idx].sum(axis=0)
        diffs[i] = f1_from_counts(*sa) - f1_from_counts(*sb)
    diff = f1_from_counts(*ca.sum(axis=0)) - f1_from_counts(*cb.sum(axis=0))
    p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    if np.all(diffs == 0):
        p = 1.0
    return {
        "diff": float(diff),
        "ic95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p": p,
    }
