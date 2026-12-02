"""Bootstrap pareado (IC 95%) para diferenças de ROC-AUC entre experimentos.

Responsável: P6 — Yasmin Mageste

Reamostra famílias de produtos com reposição; o mesmo sorteio é aplicado a todos os
modelos (pareamento). Réplicas sem as duas classes são descartadas e sorteadas de novo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _family_index(families) -> tuple[np.ndarray, list[np.ndarray]]:
    fam = pd.Series(np.asarray(families)).astype(str)
    codes, uniques = pd.factorize(fam)
    members = [np.flatnonzero(codes == k) for k in range(len(uniques))]
    return codes, members


def paired_bootstrap_delta(y_true, prob_a, prob_b, families=None, n_resamples: int = 2000,
                           seed: int = 0, alpha: float = 0.05, metric=roc_auc_score) -> dict:
    """IC percentil de metric(a) − metric(b), reamostrando famílias (ou produtos)."""
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(prob_a, dtype=float)
    b = np.asarray(prob_b, dtype=float)
    if families is None:
        families = np.arange(len(y))
    _, members = _family_index(families)
    n_fam = len(members)
    rng = np.random.default_rng(seed)
    observed = metric(y, a) - metric(y, b)
    deltas = np.empty(n_resamples)
    k = 0
    while k < n_resamples:
        draw = rng.integers(0, n_fam, n_fam)
        idx = np.concatenate([members[j] for j in draw])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        deltas[k] = metric(yb, a[idx]) - metric(yb, b[idx])
        k += 1
    low, high = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    if low > 0:
        verdict = "favorece o primeiro"
    elif high < 0:
        verdict = "favorece o segundo"
    else:
        verdict = "inconclusivo (IC inclui 0)"
    return {
        "delta": float(observed),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_delta_pos": float((deltas > 0).mean()),
        "resamples": int(n_resamples),
        "n_familias": int(n_fam),
        "interpretacao": verdict,
    }


def contrasts_table(wide: pd.DataFrame, contrasts, families=None, **kw) -> pd.DataFrame:
    """wide: colunas y_true + uma coluna de probabilidade por experimento, linhas alinhadas."""
    rows = []
    for a, b in contrasts:
        r = paired_bootstrap_delta(wide["y_true"], wide[a], wide[b], families, **kw)
        rows.append({"contraste": f"{a} - {b}", **r})
    return pd.DataFrame(rows)
