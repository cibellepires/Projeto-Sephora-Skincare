"""Curvas ROC, gráficos comparativos, matrizes de confusão e ICs.

Responsável: P6 — Yasmin Mageste
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .metrics import confusion

COLORS = {"E1": "#6b7280", "E2": "#2563eb", "E3": "#16a34a", "E4-10": "#dc2626",
          "Logística c/ preço": "#a855f7", "Dummy": "#d1d5db"}


def plot_roc(wide, experiments, path, title="Curvas ROC — teste reservado"):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for e in experiments:
        fpr, tpr, _ = roc_curve(wide["y_true"], wide[e])
        ax.plot(fpr, tpr, label=e, color=COLORS.get(e), lw=1.6)
    ax.plot([0, 1], [0, 1], ls="--", color="#9ca3af", lw=1)
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusions(wide, experiments, path, threshold=0.5):
    fig, axes = plt.subplots(1, len(experiments), figsize=(3.0 * len(experiments), 3.1))
    for ax, e in zip(np.atleast_1d(axes), experiments):
        cm = confusion(wide["y_true"], wide[e], threshold)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1], ["não alta", "alta"])
        ax.set_yticks([0, 1], ["não alta", "alta"])
        ax.set_xlabel("Previsto")
        ax.set_title(e)
    np.atleast_1d(axes)[0].set_ylabel("Real")
    fig.suptitle(f"Matrizes de confusão — teste reservado (limiar {threshold})")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_deltas(table, path, title="ΔROC-AUC com IC 95% (bootstrap pareado por família)"):
    fig, ax = plt.subplots(figsize=(6.5, 0.7 * len(table) + 1.3))
    y = np.arange(len(table))[::-1]
    err = [table["delta"] - table["ci_low"], table["ci_high"] - table["delta"]]
    ax.errorbar(table["delta"], y, xerr=err, fmt="o", color="#111827", capsize=4)
    ax.axvline(0, color="#dc2626", ls="--", lw=1)
    ax.set_yticks(y, table["rotulo"] if "rotulo" in table else table["contraste"])
    ax.set_xlabel("ΔROC-AUC")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
