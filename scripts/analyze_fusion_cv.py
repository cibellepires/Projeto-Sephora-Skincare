"""Consolida métricas, curvas e bootstrap pareado da validação cruzada de P4."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from run_fusion_cv import MLP_EXPERIMENTS, config, prediction_metrics

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


COMPARISONS = (("E4", "E2"), ("E3", "E2"), ("E2", "E1"))


def load_predictions(input_dir: Path, fold_metrics: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for run in fold_metrics.itertuples(index=False):
        path = input_dir / "predictions" / f"{run.experiment}_fold{run.fold:02d}_seed{run.seed}_predictions.csv"
        frames.append(pd.read_csv(path).assign(fold=run.fold))
    return pd.concat(frames, ignore_index=True)


def validate_predictions(predictions: pd.DataFrame, products: pd.DataFrame) -> None:
    matched = predictions.merge(products, on=["product_id", "fold"], how="left", validate="many_to_one")
    keys = ["product_id", "experiment", "seed"]
    per_run = predictions.groupby(["experiment", "seed"]).size()
    if (predictions.duplicated(keys).any() or not per_run.eq(len(products)).all()
            or not matched["y_true"].eq(matched["y"]).all() or not predictions["split"].eq("val").all()
            or not predictions["y_prob"].between(0, 1).all()):
        raise ValueError("Previsões de validação divergentes dos produtos, folds ou rótulos da P1.")


def bootstrap_auc(predictions: pd.DataFrame, products: pd.DataFrame, n_resamples: int) -> pd.DataFrame:
    mlp_predictions = predictions[predictions["experiment"].isin(MLP_EXPERIMENTS)]
    scores = mlp_predictions.pivot(index="product_id", columns=["experiment", "seed"], values="y_prob")
    scores = scores.reindex(index=products["product_id"], columns=pd.MultiIndex.from_product(
        [MLP_EXPERIMENTS, config.SEEDS], names=["experiment", "seed"],
    )).to_numpy()
    labels = products["y"].to_numpy()
    families = products.groupby(["fold", "family_id"]).ngroup().to_numpy()
    families_by_fold = [np.unique(families[products["fold"] == fold]) for fold in range(config.N_FOLDS)]
    positions = [(MLP_EXPERIMENTS.index(first), MLP_EXPERIMENTS.index(second)) for first, second in COMPARISONS]

    def auc_deltas(weights: np.ndarray) -> list[float]:
        seed_aucs = [roc_auc_score(labels, column, sample_weight=weights) for column in scores.T]
        means = np.asarray(seed_aucs).reshape(len(MLP_EXPERIMENTS), len(config.SEEDS)).mean(axis=1)
        return [means[first] - means[second] for first, second in positions]

    rng = np.random.default_rng(config.SEEDS[0])
    samples = []
    for _ in range(n_resamples):
        drawn = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in families_by_fold])
        weights = np.bincount(drawn, minlength=len(np.unique(families)))[families]
        samples.append(auc_deltas(weights))

    ci_low, ci_high = np.percentile(samples, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "comparison": [f"{first} - {second}" for first, second in COMPARISONS],
        "delta_roc_auc": auc_deltas(np.ones_like(labels)), "ci95_low": ci_low, "ci95_high": ci_high,
        "resamples": n_resamples,
    })


def learning_curves(input_dir: Path, fold_metrics: pd.DataFrame) -> pd.DataFrame:
    frames = []
    mlp_runs = fold_metrics[fold_metrics["experiment"].isin(MLP_EXPERIMENTS)]
    common_epochs = int(mlp_runs["epochs_trained"].min())
    for run in mlp_runs.itertuples(index=False):
        path = input_dir / "histories" / f"{run.experiment}_fold{run.fold:02d}_seed{run.seed}_history.csv"
        history = pd.read_csv(path).head(common_epochs)
        frames.append(history[["epoch", "train_loss", "val_loss"]].assign(experiment=run.experiment))
    return pd.concat(frames).groupby(["experiment", "epoch"], as_index=False).mean()


def plot_curves(curves: pd.DataFrame, destination: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
    for ax, (experiment, group) in zip(axes.flat, curves.groupby("experiment")):
        ax.plot(group["epoch"], group["train_loss"], color="#176182", lw=2, label="Treino")
        ax.plot(group["epoch"], group["val_loss"], color="#A74029", lw=2, ls="--", label="Validação")
        ax.set_title(experiment, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, loc="best")
    fig.supxlabel("Época")
    fig.supylabel("Log Loss média")
    fig.suptitle("Curvas de aprendizado nos 10 folds de desenvolvimento")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS)
    args = parser.parse_args()
    analysis_dir = args.results_dir / "analysis"
    figures_dir = args.results_dir / "figures"
    predictions_dir = args.results_dir / "predictions"
    for folder in (analysis_dir, figures_dir, predictions_dir):
        folder.mkdir(parents=True, exist_ok=True)

    fold_metrics = pd.read_csv(args.input_dir / "fold_metrics.csv")
    products = pd.read_csv(config.DOCS_DIR / "folds_desenvolvimento.csv")
    predictions = load_predictions(args.input_dir, fold_metrics)
    validate_predictions(predictions, products)
    oof_metrics = pd.DataFrame([
        {"experiment": experiment, "seed": seed, "n_products": len(group),
         **prediction_metrics(group["y_true"], group["y_prob"])}
        for (experiment, seed), group in predictions.groupby(["experiment", "seed"])
    ])
    comparisons = bootstrap_auc(predictions, products, config.BOOTSTRAP_RESAMPLES)
    curves = learning_curves(args.input_dir, fold_metrics)

    fold_metrics.to_csv(analysis_dir / "p4_cv_folds.csv", index=False)
    oof_metrics.to_csv(analysis_dir / "p4_cv_oof.csv", index=False)
    comparisons.to_csv(analysis_dir / "p4_cv_bootstrap.csv", index=False)
    curves.to_csv(analysis_dir / "p4_cv_curvas.csv", index=False)
    predictions[config.PREDICTION_COLUMNS].to_csv(predictions_dir / "p4_cv_oof.csv.gz", index=False,
                                                 compression={"method": "gzip", "mtime": 0})
    plot_curves(curves, figures_dir / "p4_cv_log_loss.png")
    print(oof_metrics.to_string(index=False))
    print(comparisons.to_string(index=False))


if __name__ == "__main__":
    main()
