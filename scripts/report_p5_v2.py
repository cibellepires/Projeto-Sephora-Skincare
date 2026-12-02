"""Confere os resultados da CV v2 e gera as figuras comparativas da etapa 10a."""
from __future__ import annotations

import json
import math
import shutil
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

experiments = ("E1", "E2", "E3", "E4")
seeds = (42, 123, 2024, 7, 99)
epoch_range = list(range(1, 11))
metrics = ("train_loss", "val_loss", "generalization_gap")
artifacts = Path(".venv/p5_v2")
results = Path("results")
analysis = results / "analysis"
figures = results / "figures"
choice = json.loads((artifacts / "choice.json").read_text(encoding="utf-8"))
registry = pd.read_csv(artifacts / "cv/registry.csv")
expected = set(product(experiments, range(10), seeds))
assert len(registry) == len(expected) == 200
assert set(registry[["experiment", "fold", "seed"]].itertuples(index=False, name=None)) == expected
assert registry["git_dirty"].eq(False).all() and registry["split"].eq("val").all()
assert registry["git_commit"].eq(choice["source_commit"]).all()
grid = pd.read_csv(artifacts / "p5_grade_hparams_ext.csv")
assert len(grid) == 24 and set(grid.loc[grid["selected"], "experiment"]) == set(experiments)
assert grid.loc[grid["selected"], "improves_both_vs_v1"].all()

products = pd.read_csv("data/processed/documentacao/folds_desenvolvimento.csv")
folds = {fold: frame.set_index("product_id")["y"].sort_index() for fold, frame in products.groupby("fold")}
histories, metadata, predictions = [], [], []
for experiment, fold, seed in sorted(expected):
    run = f"{experiment}_fold{fold:02d}_seed{seed}"
    history = pd.read_csv(artifacts / "cv/histories" / f"{run}_history.csv")
    meta = json.loads((artifacts / "cv/histories" / f"{run}_metadata.json").read_text(encoding="utf-8"))
    assert (meta["experiment_name"], meta["fold"], meta["seed"]) == (experiment, fold, seed)
    assert meta["hyperparameters"]["weight_decay"] == choice["weight_decay"]
    assert meta["hyperparameters"]["model_hparams"]["dropout"] == choice["dropout"]
    assert history["epoch"].tolist() == list(range(1, meta["epochs_trained"] + 1))
    assert history.loc[history["val_loss"].idxmin(), "epoch"] == meta["best_epoch"]
    np.testing.assert_allclose(history["generalization_gap"], history["val_loss"] - history["train_loss"],
                               atol=1e-12)
    histories.append(history.loc[history["epoch"].isin(epoch_range), ["epoch", *metrics]].assign(experiment=experiment))
    metadata.append(meta)

    scores = pd.read_csv(artifacts / "cv/predictions" / f"{run}_predictions.csv").set_index("product_id").sort_index()
    assert scores["split"].eq("val").all() and scores["experiment"].eq(experiment).all()
    assert scores["seed"].eq(seed).all() and scores["y_prob"].between(0, 1).all()
    assert scores.index.equals(folds[fold].index)
    np.testing.assert_array_equal(scores["y_true"], folds[fold])
    predictions.append(scores.reset_index())

groups = pd.concat(histories, ignore_index=True).groupby(["experiment", "epoch"])
curves = groups.size().rename("n").to_frame()
assert len(curves) == 40 and curves["n"].eq(50).all()
for metric in metrics:
    curves[f"{metric}_mean"] = groups[metric].mean()
    curves[f"{metric}_sd"] = groups[metric].std(ddof=1)
new = curves.reset_index()
old = pd.read_csv(analysis / "p5_curvas_resumo.csv")
assert len(old) == 40 and old["n"].eq(50).all()
comparison = pd.concat([old.assign(configuration="v1"), new.assign(configuration="v2")], ignore_index=True)
comparison.to_csv(analysis / "p5_curvas_resumo_v2.csv", index=False, float_format="%.8f")
shutil.copyfile(artifacts / "p5_grade_hparams_ext.csv", analysis / "p5_grade_hparams_ext.csv")
shutil.copyfile(artifacts / "cv/registry.csv", analysis / "p5_cv_registry_v2.csv")

runs = pd.DataFrame(metadata)
epochs = runs.groupby("experiment_name")["best_epoch"].agg(["size", "median", "min", "max"])
overall_epoch = float(runs["best_epoch"].median())
print("Melhor época por arquitetura:")
print(epochs.to_string())
print(f"Mediana geral: {overall_epoch:g}. Épocas do ajuste final: {math.floor(overall_epoch + 0.5)}.")
print("Menores perdas médias de validação e gap médio nas épocas 4 e 10:")
for experiment in experiments:
    for label, frame in (("v1", old), ("v2", new)):
        data = frame.loc[frame["experiment"].eq(experiment)].set_index("epoch")
        print(experiment, label, int(data["val_loss_mean"].idxmin()), round(data["val_loss_mean"].min(), 5),
              round(data.at[4, "generalization_gap_mean"], 5), round(data.at[10, "generalization_gap_mean"], 5))

scores = pd.concat(predictions, ignore_index=True)
assert len(scores) == 2109 * len(experiments) * len(seeds)
assert not scores.duplicated(["experiment", "seed", "product_id"]).any()
y_true = products.set_index("product_id")["y"]
summary = []
for experiment in experiments:
    probabilities = scores.loc[scores["experiment"].eq(experiment)].pivot(
        index="product_id", columns="seed", values="y_prob",
    ).reindex(y_true.index)
    assert probabilities.shape == (2109, 5) and not probabilities.isna().any().any()
    average = probabilities.mean(axis=1)
    aucs = [roc_auc_score(y_true, probabilities[seed]) for seed in seeds]
    summary.append({
        "experiment": experiment, "n_products": len(y_true), "n_seeds": len(seeds),
        **{f"auc_oof_seed_{seed}": auc for seed, auc in zip(seeds, aucs)},
        "auc_oof_mean": np.mean(aucs), "auc_oof_sd": np.std(aucs, ddof=1),
        "auc_oof_mean_probability": roc_auc_score(y_true, average),
        "log_loss_oof_mean_probability": log_loss(y_true, average, labels=[0, 1]),
        "best_epoch_median": epochs.at[experiment, "median"],
        "best_epoch_min": epochs.at[experiment, "min"], "best_epoch_max": epochs.at[experiment, "max"],
    })
pd.DataFrame(summary).to_csv(analysis / "p5_cv_resumo_v2.csv", index=False, float_format="%.8f")
print(pd.DataFrame(summary).to_string(index=False))

labels = ("v1 · dropout 0 · weight decay 0,01",
          f"v2 · dropout {choice['dropout']:g} · weight decay {choice['weight_decay']:g}".replace(".", ","))
train_color, val_color = "#176d89", "#a83e32"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#26354a", "axes.edgecolor": "#94a3b8", "axes.titlecolor": "#14213a",
    "xtick.color": "#475569", "ytick.color": "#475569", "text.color": "#14213a",
})
fig, axes = plt.subplots(4, 2, figsize=(11.2, 11.0), sharex=True, sharey=True)
fig.subplots_adjust(left=0.10, right=0.96, top=0.85, bottom=0.10, wspace=0.16, hspace=0.38)
fig.suptitle("Perda de treino e validação por época", x=0.10, y=0.975, ha="left", fontsize=17, weight="bold")
fig.text(0.10, 0.934, "Validação de desenvolvimento · 50 execuções por arquitetura, época e configuração",
         color="#475569")
for column, (label, data) in enumerate(zip(labels, (old, new))):
    axes[0, column].annotate(label, xy=(0, 1.28), xycoords="axes fraction", weight="bold", fontsize=11)
    for row, experiment in enumerate(experiments):
        ax = axes[row, column]
        history = data.loc[data["experiment"].eq(experiment)]
        for metric, color, style, marker in (
            ("train_loss", train_color, "-", "o"), ("val_loss", val_color, "--", "s"),
        ):
            center, spread = history[f"{metric}_mean"], history[f"{metric}_sd"]
            ax.fill_between(history["epoch"], center - spread, center + spread, color=color, alpha=0.13, linewidth=0)
            ax.plot(history["epoch"], center, color=color, linestyle=style, marker=marker, markersize=3, linewidth=1.8)
        ax.set_title(experiment, loc="left", weight="bold")
        ax.set_xticks(epoch_range)
        ax.grid(axis="y", color="#e2e8f0", linewidth=0.75)
        ax.set_axisbelow(True)
fig.supxlabel("Época", y=0.06)
fig.supylabel("Log Loss", x=0.033, y=0.50)
fig.legend(handles=[
    Line2D([0], [0], color=train_color, marker="o", label="Treino"),
    Line2D([0], [0], color=val_color, linestyle="--", marker="s", label="Validação"),
], loc="lower left", bbox_to_anchor=(0.095, 0.013), ncol=2, frameon=False)
fig.text(0.96, 0.030, "Linhas = médias · faixas = ±1 DP", ha="right", color="#475569")
fig.savefig(figures / "p5_curvas_treino_validacao_v2.png", dpi=170, facecolor="white")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.7), sharex=True, sharey=True)
fig.subplots_adjust(left=0.11, right=0.96, top=0.74, bottom=0.23, wspace=0.15)
fig.suptitle("Gap de generalização por época", x=0.11, y=0.96, ha="left", fontsize=17, weight="bold")
fig.text(0.11, 0.88, "Validação menos treino · médias de 50 execuções por arquitetura, época e configuração",
         color="#475569")
colors, markers, styles = ("#176d89", "#a83e32", "#6743a1", "#247249"), ("o", "s", "^", "D"), ("-", "--", "-.", ":")
for ax, label, data in zip(axes, labels, (old, new)):
    for experiment, color, marker, style in zip(experiments, colors, markers, styles):
        history = data.loc[data["experiment"].eq(experiment)]
        ax.plot(history["epoch"], history["generalization_gap_mean"], color=color, marker=marker,
                linestyle=style, linewidth=1.8, markersize=4, label=experiment)
    ax.axhline(0, color="#64748b", linewidth=0.8)
    ax.set_xticks(epoch_range)
    ax.set_title(label, loc="left", weight="bold")
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.75)
    ax.set_axisbelow(True)
fig.supxlabel("Época", y=0.13)
fig.supylabel("Diferença de Log Loss", x=0.030, y=0.50)
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=4, frameon=False)
fig.savefig(figures / "p5_gap_por_epoca_v2.png", dpi=170, facecolor="white")
plt.close(fig)
