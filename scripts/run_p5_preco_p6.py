"""Executa a entrega de preço conforme o protocolo versionado, sem pontuar o teste."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, log_loss,
                             roc_auc_score)

from scripts.run_p5_v2 import require_clean_checkout
from src import config
from src.experiments.baselines import baseline_estimators, baseline_features
from src.experiments.run_experiments import _input_hashes, _write_registry
from src.training import (TrainConfig, load_checkpoint, load_p1_fold, p1_fold_paths, predict_split, run_name,
                          save_predictions, split_from_frame, train_model_fixed)
from src.training.data import read_p1_csv

PROTOCOL = "docs/p5_preco_entrega_p6.md"
BASELINES = ("E0_DUMMY", "E0_LOGREG_COM_PRECO", "E0_LOGREG_SEM_PRECO")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def fold_data(fold, hashes):
    paths = p1_fold_paths(fold)
    if _input_hashes(paths) != hashes:
        raise ValueError(f"Os CSVs do fold {fold} mudaram.")
    splits = load_p1_fold(fold)
    if _input_hashes(paths) != hashes:
        raise ValueError(f"Os CSVs do fold {fold} mudaram durante a leitura.")
    return splits


def frame(split, experiment, seed, probabilities):
    return pd.DataFrame({
        "product_id": split.product_id, "y_true": split.y.astype(int), "y_prob": probabilities.astype(np.float64),
        "experiment": experiment, "seed": seed, "split": split.name,
    }, columns=config.PREDICTION_COLUMNS)


def fit(experiment, seed, train, output, cfg, dropout, tag):
    if experiment in BASELINES:
        estimator, with_price = {name: (model, price) for name, model, price in baseline_estimators()}[experiment]
        start = time.perf_counter()
        estimator.fit(baseline_features(train, with_price), train.y)
        return estimator, with_price, {
            "args": {"estimator": type(estimator).__name__, "params": estimator.get_params(), "with_price": with_price},
            "training_time_seconds": time.perf_counter() - start,
        }
    kwargs = {"dropout": dropout}
    if experiment in ("E4-10", "E4-16"):
        kwargs["exp_hidden_size"] = int(experiment.split("-")[1])
    result = train_model_fixed(experiment, train, seed, cfg, kwargs, output_dir=output, tag=tag)
    return result.model, None, {
        "args": result.metadata["hyperparameters"],
        "training_time_seconds": result.metadata["training_time_seconds"],
        "checkpoint_path": result.checkpoint_path.relative_to(output).as_posix(),
        "history_path": result.history_path.relative_to(output).as_posix(),
        "metadata_path": result.metadata_path.relative_to(output).as_posix(),
    }


def predict(model, with_price, split, experiment, seed):
    if with_price is not None:
        return frame(split, experiment, seed, model.predict_proba(baseline_features(split, with_price))[:, 1])
    predictions = predict_split(model, split, experiment, seed)
    predictions["y_prob"] = predictions["y_prob"].astype(np.float64)
    return predictions


def save_run(predictions, output, tag, details):
    experiment, seed = predictions[["experiment", "seed"]].iloc[0]
    suffix = "_fixed" if "checkpoint_path" in details else ""
    path = Path("predictions") / f"{run_name(experiment, int(seed), tag)}{suffix}_predictions.csv"
    save_predictions(predictions, output / path)
    return {**details, "prediction_path": path.as_posix(), "args": json.dumps(details["args"], sort_keys=True)}


def cv_run(experiment, fold, seed, hashes, output, cfg, dropout):
    splits = fold_data(fold, hashes)
    tag = f"fold{fold:02d}"
    model, with_price, details = fit(experiment, seed, splits["train"], output, cfg, dropout, tag)
    return save_run(predict(model, with_price, splits["val"], experiment, seed), output, tag, details)


def input_fields(paths, hashes):
    return {field: value for (split, path), sha in zip(paths.items(), hashes)
            for field, value in ((f"{split}_csv", path.relative_to(config.ROOT).as_posix()), (f"{split}_sha256", sha))}


def new_row(common, experiment, fold, seed, split, **details):
    return {**common, **details, "experiment": experiment, "fold": fold, "seed": seed, "split": split}


def summarize_cv(rows, output, models, seeds, threshold):
    manifest = pd.read_csv(config.DOCS_DIR / "folds_desenvolvimento.csv").set_index("product_id")
    expected = {(model, fold, seed) for fold in range(config.N_FOLDS) for model in (*models, *BASELINES)
                for seed in (seeds if model in models else [seeds[0]])}
    if set(rows) != expected or len(manifest) != 2109 or not manifest.index.is_unique:
        raise ValueError("Grade ou manifesto de desenvolvimento incompleto.")
    scores = {}
    for (experiment, fold, seed), row in rows.items():
        data = pd.read_csv(output / row["prediction_path"]).set_index("product_id")
        answer = manifest.loc[manifest["fold"].eq(fold), "y"].sort_index()
        data = data.sort_index()
        if (not data.index.equals(answer.index) or not data["y_true"].eq(answer).all()
                or not data["split"].eq("val").all() or not data["seed"].eq(seed).all()
                or not data["experiment"].eq(experiment).all() or not data["y_prob"].between(0, 1).all()):
            raise ValueError(f"Previsões OOF inválidas em {row['prediction_path']}.")
        if experiment in models:
            history = pd.read_csv(output / row["history_path"])
            if history["epoch"].tolist() != list(range(1, 7)):
                raise ValueError("Histórico incompatível com seis épocas fixas.")
        scores.setdefault((experiment, seed), []).append(data["y_prob"])
    summary = []
    for model in (*models, *BASELINES):
        observed = seeds if model in models else [seeds[0]]
        probabilities = np.column_stack([
            pd.concat(scores[model, seed], verify_integrity=True).reindex(manifest.index) for seed in observed
        ])
        y = manifest["y"]
        mean = probabilities.mean(axis=1)
        aucs = [roc_auc_score(y, p) for p in probabilities.T]
        summary.append({
            "experiment": model, "n_products": len(y), "n_seeds": len(observed),
            **{f"auc_oof_seed_{seed}": auc for seed, auc in zip(observed, aucs)},
            "auc_oof_mean": np.mean(aucs), "auc_oof_sd": np.std(aucs, ddof=1) if len(aucs) > 1 else 0.0,
            "auc_oof_mean_probability": roc_auc_score(y, mean), "log_loss": log_loss(y, mean),
            "f1_macro": f1_score(y, mean >= threshold, average="macro"),
            "average_precision": average_precision_score(y, mean),
            "balanced_accuracy": balanced_accuracy_score(y, mean >= threshold),
        })
    pd.DataFrame(summary).to_csv(output / "cv_summary.csv", index=False)


def development(output, jobs, protocol, common):
    if (output / "registry.csv").exists():
        raise FileExistsError("A rodada de desenvolvimento requer uma pasta de saída nova.")
    output.mkdir(parents=True, exist_ok=True)
    seeds = protocol["seeds"]
    models = [*protocol["primary_models"], protocol["sensitivity_model"]]
    cfg = TrainConfig(max_epochs=protocol["epochs"], weight_decay=protocol["weight_decay"], device="cpu")
    paths = {fold: p1_fold_paths(fold) for fold in range(config.N_FOLDS)}
    hashes = {fold: _input_hashes(csvs) for fold, csvs in paths.items()}
    rows = {}
    with ProcessPoolExecutor(max_workers=jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = {
            pool.submit(cv_run, experiment, fold, seed, hashes[fold], output, cfg, protocol["dropout"]):
            (experiment, fold, seed)
            for fold, experiment in product(range(config.N_FOLDS), [*models, *BASELINES])
            for seed in (seeds if experiment in models else [seeds[0]])
        }
        for count, future in enumerate(as_completed(futures), 1):
            experiment, fold, seed = futures[future]
            rows[experiment, fold, seed] = new_row(
                common, experiment, fold, seed, "val", **future.result(), **input_fields(paths[fold], hashes[fold]),
            )
            if count % 25 == 0 or count == len(futures):
                _write_registry(output / "registry.csv", rows)
                print(f"Desenvolvimento: {count}/{len(futures)}.", flush=True)
    summarize_cv(rows, output, models, seeds, protocol["classification_threshold"])


def final(output, protocol, common):
    prior = pd.read_csv(output / "registry.csv", keep_default_na=False, dtype={"training_time_seconds": str})
    if (len(prior) != 280 or not prior["split"].eq("val").all() or not prior["git_commit"].eq(common["git_commit"]).all()
            or not prior["protocol_commit"].eq(common["protocol_commit"]).all()
            or not (output / "cv_summary.csv").is_file()):
        raise ValueError("A CV validada deve preceder o ajuste final, no mesmo commit.")
    if any((output / "predictions").glob("*_final_*")):
        raise FileExistsError("Já existem previsões finais nesta pasta.")

    seeds = protocol["seeds"]
    models = protocol["primary_models"]
    torch.set_num_threads(1)
    cfg = TrainConfig(max_epochs=protocol["epochs"], weight_decay=protocol["weight_decay"], device="cpu")
    train_path = config.DATA_PROCESSED / "treino_com_preco_padronizado.csv"
    train_hash = digest(train_path)
    train = split_from_frame(read_p1_csv(train_path), "train")
    if len(train) != 2109 or train_hash != digest(train_path):
        raise ValueError("Matriz global de desenvolvimento inválida.")
    fitted = {}
    for experiment in (*models, *BASELINES):
        for seed in (seeds if experiment in models else [seeds[0]]):
            model, with_price, details = fit(experiment, seed, train, output, cfg, protocol["dropout"], "final")
            if "checkpoint_path" in details:
                model = output / details["checkpoint_path"]
            fitted[experiment, seed] = (model, with_price, details)
    print("Ajustes finais concluídos. Carregando a matriz reservada para previsão.", flush=True)

    if require_clean_checkout() != common["git_commit"]:
        raise RuntimeError("O código mudou durante o ajuste final.")
    test_path = config.DATA_PROCESSED / "teste_com_preco_padronizado.csv"
    test_hash = digest(test_path)
    test = split_from_frame(read_p1_csv(test_path), "test", base_columns=train.base_columns)
    if (len(test) != 528 or len(set(test.product_id)) != 528 or set(test.product_id) & set(train.product_id)
            or digest(test_path) != test_hash):
        raise ValueError("Matriz reservada inválida.")
    manifest = pd.read_csv(config.DOCS_DIR / "particoes.csv").query("split == 'teste'").set_index("product_id")
    if (not manifest.index.is_unique or set(manifest.index) != set(test.product_id)
            or manifest["family_id"].isna().any() or not np.array_equal(manifest.loc[test.product_id, "y"], test.y)):
        raise ValueError("O manifesto de famílias diverge da matriz reservada.")
    manifest[["family_id"]].to_csv(output / "test_families.csv")

    rows = {(row["experiment"], row["fold"], row["seed"]): row for row in prior.to_dict("records")}
    final_fields = input_fields({"train": train_path, "test": test_path}, (train_hash, test_hash))
    for experiment in (*models, *BASELINES):
        forecasts = []
        for seed in (seeds if experiment in models else [seeds[0]]):
            model, with_price, details = fitted[experiment, seed]
            if isinstance(model, Path):
                model, _ = load_checkpoint(model)
            prediction = predict(model, with_price, test, experiment, seed)
            forecasts.append(prediction["y_prob"].to_numpy())
            rows[experiment, -1, seed] = new_row(
                common, experiment, -1, seed, "test", **final_fields, **save_run(prediction, output, "final", details),
            )
        if experiment in models:
            average = frame(test, experiment, -1, np.mean(forecasts, axis=0, dtype=np.float64))
            rows[experiment, -1, -1] = new_row(
                common, experiment, -1, -1, "test", **final_fields,
                **save_run(average, output, "final_ensemble", {"args": protocol}),
            )
    _write_registry(output / "registry.csv", rows)
    print(f"{len(rows) - len(prior)} arquivos finais de previsão.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "final"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(config.ROOT) or args.jobs < 1:
        parser.error("Use uma pasta externa ao worktree e um número positivo de jobs.")
    commit = require_clean_checkout()
    protocol_commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", PROTOCOL], cwd=config.ROOT, text=True,
    ).strip()
    if not protocol_commit:
        raise ValueError("O protocolo deve estar commitado.")
    section = re.search(r"```json\s+(.*?)\s+```", (config.ROOT / PROTOCOL).read_text(encoding="utf-8"), re.DOTALL)
    protocol = json.loads(section.group(1))
    common = {"git_commit": commit, "git_dirty": False, "protocol_commit": protocol_commit,
              "torch_version": str(torch.__version__), "python_version": platform.python_version()}
    if args.stage == "dev":
        development(output, args.jobs, protocol, common)
    else:
        final(output, protocol, common)


if __name__ == "__main__":
    main()
