"""ROC-AUC, Log Loss, F1-Macro, Average Precision, Balanced Accuracy e Generalization Gap.

Responsável: P6 — Yasmin Mageste
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)

THRESHOLD = 0.5
METRIC_NAMES = ["roc_auc", "log_loss", "f1_macro", "average_precision", "balanced_accuracy"]


def compute_metrics(y_true, y_prob, threshold: float = THRESHOLD) -> dict:
    """Métricas do protocolo para um vetor de rótulos e probabilidades da classe positiva."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1 - 1e-15)
    y_hat = (p >= threshold).astype(int)
    return {
        "n": int(len(y)),
        "prevalencia": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "f1_macro": float(f1_score(y, y_hat, average="macro", zero_division=0)),
        "average_precision": float(average_precision_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_hat)),
    }


def confusion(y_true, y_prob, threshold: float = THRESHOLD) -> np.ndarray:
    """Matriz 2x2 [[TN, FP], [FN, TP]] no limiar dado."""
    y_hat = (np.asarray(y_prob) >= threshold).astype(int)
    return confusion_matrix(np.asarray(y_true, dtype=int), y_hat, labels=[0, 1])


def generalization_gap(val_loss: float, train_loss: float) -> float:
    """Gap = LogLoss_validação − LogLoss_treinamento (positivo sugere sobreajuste)."""
    return float(val_loss - train_loss)


def metrics_table(preds: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Uma linha por experimento a partir de previsões no formato padronizado."""
    rows = []
    for exp, g in preds.groupby("experiment", sort=False):
        rows.append({"experiment": exp, **compute_metrics(g["y_true"], g["y_prob"], threshold)})
    return pd.DataFrame(rows)
