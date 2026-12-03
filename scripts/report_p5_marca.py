"""Confere e resume a validação cruzada da marca e os contrastes por família."""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from scripts.run_p5_marca import BASELINES, MLPS, matched_width, read_protocol
from src import config

CONTRASTS = (("E2m", "E1m"), ("E3m", "E2m"), ("E4m", "E2m"), ("E4m_cap", "E2m"))


def load_runs(output: Path, manifest: pd.DataFrame, seeds: list[int], protocol_commit: str, protocol: dict):
    registry = pd.read_csv(output / "registry.csv")
    expected = set(product((*MLPS, *BASELINES), range(config.N_FOLDS), seeds))
    assert len(registry) == len(expected)
    assert set(registry[["experiment", "fold", "seed"]].itertuples(index=False, name=None)) == expected
    assert registry["git_dirty"].eq(False).all() and registry["split"].eq("val").all()
    assert registry["git_commit"].nunique() == 1 and registry["protocol_commit"].eq(protocol_commit).all()
    for split in ("train", "val"):
        for path, sha in registry[[f"{split}_csv", f"{split}_sha256"]].drop_duplicates().itertuples(index=False):
            assert hashlib.sha256((config.ROOT / path).read_bytes()).hexdigest() == sha
    by_fold = {fold: group["y"].sort_index() for fold, group in manifest.groupby("fold")}
    predictions, metadata = [], []
    for run in registry.itertuples(index=False):
        scores = pd.read_csv(output / run.prediction_path)
        assert scores.columns.tolist() == config.PREDICTION_COLUMNS
        assert scores["split"].eq("val").all() and scores["seed"].eq(run.seed).all()
        assert scores["experiment"].eq(run.experiment).all() and scores["y_prob"].between(0, 1).all()
        labels = by_fold[run.fold]
        scores = scores.set_index("product_id").sort_index()
        assert scores.index.equals(labels.index) and scores["y_true"].eq(labels).all()
        predictions.append(scores.reset_index())

        meta = json.loads((output / run.metadata_path).read_text(encoding="utf-8"))
        assert (meta["experiment_name"], meta["fold"], meta["seed"]) == (run.experiment, run.fold, run.seed)
        assert len(meta["exp_columns"]) == meta["in_exp"] and meta["in_exp"] > 0
        assert all(column.startswith("categoricas__brand_name_") for column in meta["exp_columns"])
        width = None
        if run.experiment in MLPS:
            hparams = meta["hyperparameters"]
            assert hparams["model_hparams"]["dropout"] == protocol["dropout"]
            assert hparams["weight_decay"] == protocol["weight_decay"]
            assert (hparams["optimizer"], hparams["loss"]) == ("AdamW", "BCEWithLogitsLoss")
            assert (hparams["batch_size"], hparams["patience"], hparams["max_epochs"]) == (32, 15, 150)
            width = hparams["model_hparams"].get("exp_hidden_size")
            history = pd.read_csv(output / run.history_path)
            assert len(history) == meta["epochs_trained"]
            assert history.loc[history["val_loss"].idxmin(), "epoch"] == meta["best_epoch"]
            assert (output / run.checkpoint_path).is_file()
        metadata.append({
            "experiment": run.experiment, "fold": run.fold, "seed": run.seed,
            "in_base": meta["in_base"], "in_exp": meta["in_exp"], "in_exp_used": meta["in_exp_used"],
            "trainable_params": meta["num_trainable_params"], "exp_hidden_size": width,
        })
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(metadata)


def capacity_by_fold(meta: pd.DataFrame) -> pd.DataFrame:
    fields = ["in_base", "in_exp", "in_exp_used", "trainable_params", "exp_hidden_size"]
    grouped = meta.groupby(["experiment", "fold"])
    assert grouped[fields].nunique(dropna=False).le(1).all().all()
    capacity = grouped[fields].first().reset_index()
    mlp = capacity.loc[capacity["experiment"].isin(MLPS)].copy()
    reference = mlp.loc[mlp["experiment"].eq("E1m")].set_index("fold")["trainable_params"]
    early = mlp.loc[mlp["experiment"].eq("E2m")].set_index("fold")["trainable_params"]
    mlp["delta_params_vs_E1m"] = mlp["trainable_params"] - mlp["fold"].map(reference)
    mlp["delta_params_vs_E2m"] = mlp["trainable_params"] - mlp["fold"].map(early)
    match = mlp.loc[mlp["experiment"].eq("E4m_cap")]
    assert match["delta_params_vs_E2m"].abs().le((match["in_exp"] + 2) / 2).all()
    assert np.array_equal(match["exp_hidden_size"], match["in_exp"].map(matched_width))
    return mlp, capacity


def summarize(scores: pd.DataFrame, labels: pd.Series, capacity: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    rows = []
    for experiment in (*MLPS, *BASELINES):
        predictions = scores[experiment][seeds]
        aucs = [roc_auc_score(labels, predictions[seed]) for seed in seeds]
        average = predictions.mean(axis=1)
        params = capacity.loc[capacity["experiment"].eq(experiment), "trainable_params"]
        rows.append({
            "experiment": experiment, "n_products": len(labels), "n_seeds": len(seeds),
            **{f"auc_oof_seed_{seed}": auc for seed, auc in zip(seeds, aucs)},
            "auc_oof_mean": np.mean(aucs), "auc_oof_sd": np.std(aucs, ddof=1),
            "auc_oof_mean_probability": roc_auc_score(labels, average),
            "log_loss_oof_mean_probability": log_loss(labels, average, labels=[0, 1]),
            "trainable_params_mean": params.mean(), "trainable_params_min": params.min(),
            "trainable_params_max": params.max(),
        })
    return pd.DataFrame(rows)


def paired_family_bootstrap(scores: pd.DataFrame, manifest: pd.DataFrame, resamples: int) -> pd.DataFrame:
    labels = manifest["y"].to_numpy()
    groups, families = pd.factorize(manifest["family_id"], sort=True)
    assert (groups >= 0).all()
    averages = {experiment: scores[experiment].mean(axis=1).to_numpy() for experiment in MLPS}

    def contrasts(weights=None):
        aucs = {experiment: roc_auc_score(labels, values, sample_weight=weights)
                for experiment, values in averages.items()}
        return [aucs[first] - aucs[second] for first, second in CONTRASTS]

    samples = []
    rng = np.random.default_rng(42)
    while len(samples) < resamples:
        draw = rng.integers(len(families), size=len(families))
        weights = np.bincount(draw, minlength=len(families))[groups]
        if weights[labels == 0].sum() and weights[labels == 1].sum():
            samples.append(contrasts(weights))
    limits = np.percentile(samples, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "comparison": [f"{first}-{second}" for first, second in CONTRASTS],
        "delta_auc_oof": contrasts(),
        "ci95_low": limits[0], "ci95_high": limits[1],
        "n_products": len(labels), "n_families": len(families), "n_resamples": resamples, "bootstrap_seed": 42,
        "interpretation": ["inconclusivo" if low <= 0 <= high else
                           "favorece o primeiro" if low > 0 else "favorece o segundo"
                           for low, high in zip(*limits)],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    protocol_commit, protocol = read_protocol()
    seeds = protocol["seeds"]
    manifest = pd.read_csv(config.DOCS_DIR / "folds_desenvolvimento.csv").set_index("product_id")
    assert len(manifest) == 2109 and manifest.index.is_unique
    assert manifest.groupby("family_id")["fold"].nunique().eq(1).all()
    predictions, meta = load_runs(args.output_dir, manifest, seeds, protocol_commit, protocol)
    assert not predictions.duplicated(["product_id", "experiment", "seed"]).any()
    scores = predictions.pivot(index="product_id", columns=["experiment", "seed"], values="y_prob").reindex(manifest.index)
    assert scores.shape == (len(manifest), (len(MLPS) + len(BASELINES)) * len(seeds)) and not scores.isna().any().any()
    capacity, all_capacity = capacity_by_fold(meta)
    pairs = pd.read_csv(config.DOCS_DIR / "familias_candidatas_revisao.csv", usecols=["id_a", "id_b"])
    keep = ~manifest.index.isin(set(pairs.to_numpy().ravel()))
    full = summarize(scores, manifest["y"], all_capacity, seeds)
    sensitivity = summarize(scores.loc[keep], manifest.loc[keep, "y"], all_capacity, seeds)
    bootstrap = paired_family_bootstrap(scores, manifest, 2000)
    analysis = args.output_dir / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("p5_marca_cv_resumo.csv", full),
        ("p5_marca_sensibilidade.csv", sensitivity),
        ("p5_marca_bootstrap.csv", bootstrap),
        ("p5_marca_capacidade_por_fold.csv", capacity),
    ):
        table.to_csv(analysis / name, index=False, float_format="%.8f")
    print(f"{len(manifest)} OOF. Sensibilidade: {keep.sum()} produtos, excluídos {(~keep).sum()}.")
    print(full.to_string(index=False))
    print(sensitivity.to_string(index=False))
    print(bootstrap.to_string(index=False))
    print(capacity.groupby("experiment")[["in_base", "in_exp", "exp_hidden_size", "trainable_params",
                                          "delta_params_vs_E1m", "delta_params_vs_E2m"]].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
