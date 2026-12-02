"""Treina os modelos de marca nos folds de desenvolvimento, com o protocolo P5 v2."""
from __future__ import annotations

import argparse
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
import sklearn
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from scripts.run_p5_v2 import require_clean_checkout
from src import config
from src.experiments.run_experiments import _input_hashes, _write_registry
from src.models.mlp import DEFAULT_HIDDEN_SIZES
from src.training import TrainConfig, load_p1_fold, p1_fold_paths, predict_split, run_name, save_predictions, train_model

MLPS = ("E1m", "E2m", "E3m", "E4m", "E4m_cap")
BASELINES = ("E0m_DUMMY", "E0m_LOGREG_COM_MARCA", "E0m_LOGREG_SEM_MARCA")
BRAND_PREFIX = "categoricas__brand_name_"
PROTOCOL_PATH = "docs/p5_protocolo_v2.md"


def read_protocol() -> tuple[str, dict]:
    path = config.ROOT / PROTOCOL_PATH
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", PROTOCOL_PATH], cwd=config.ROOT, text=True,
    ).strip()
    section = re.search(r"```json\s+(.*?)\s+```", path.read_text(encoding="utf-8"), re.DOTALL)
    if not commit or section is None:
        raise RuntimeError("O protocolo v2 versionado deve incluir a configuração JSON.")
    return commit, json.loads(section.group(1))


@lru_cache(maxsize=1)
def load_brand_fold(fold: int, hashes: tuple[str, str]):
    paths = p1_fold_paths(fold)
    if _input_hashes(paths) != hashes:
        raise ValueError(f"Os CSVs do fold {fold:02d} mudaram.")
    columns = {
        split: [col for col in pd.read_csv(path, nrows=0).columns if col.startswith(BRAND_PREFIX)]
        for split, path in paths.items()
    }
    if not columns["train"] or set(columns["train"]) != set(columns["val"]):
        raise ValueError(f"Bloco de marca ausente ou divergente no fold {fold:02d}.")
    splits = load_p1_fold(fold, exp_columns=columns["train"])
    for split in splits.values():
        if config.EXPERIMENTAL_FEATURE not in split.base_columns:
            raise ValueError(f"Preço fora de x_base no fold {fold:02d}.")
        if any(column.startswith(BRAND_PREFIX) for column in split.base_columns):
            raise ValueError(f"Marca misturada a x_base no fold {fold:02d}.")
    if _input_hashes(paths) != hashes:
        raise ValueError(f"Os CSVs do fold {fold:02d} mudaram durante a leitura.")
    return splits["train"], splits["val"]


def matched_width(in_exp: int, first_width: int = DEFAULT_HIDDEN_SIZES[0]) -> int:
    # O ramo k -> h -> 1 inclui (k + 2) * h + 1 parâmetros.
    target = first_width * in_exp
    return max(1, (2 * (target - 1) + in_exp + 2) // (2 * (in_exp + 2)))


def fit_run(experiment: str, fold: int, seed: int, hashes: tuple[str, str],
            output: Path, train_config: TrainConfig, dropout: float) -> dict:
    train, val = load_brand_fold(fold, hashes)
    name = run_name(experiment, seed, tag=f"fold{fold:02d}")
    if experiment in MLPS:
        model_kwargs = {"dropout": dropout}
        if experiment == "E4m_cap":
            model_kwargs["exp_hidden_size"] = matched_width(train.in_exp)
        fit = train_model(
            experiment, train, val, seed, train_config, model_kwargs, output_dir=output, tag=f"fold{fold:02d}",
            extra_metadata={"fold": fold, "in_exp_used": 0 if experiment == "E1m" else train.in_exp},
        )
        probabilities = predict_split(fit.model, val, experiment, seed)["y_prob"].to_numpy()
        details = {
            "args": fit.metadata["hyperparameters"],
            "checkpoint_path": str(fit.checkpoint_path.relative_to(output)),
            "history_path": str(fit.history_path.relative_to(output)),
            "metadata_path": str(fit.metadata_path.relative_to(output)),
            "training_time_seconds": fit.metadata["training_time_seconds"],
        }
    else:
        with_brand = experiment == "E0m_LOGREG_COM_MARCA"
        estimator = (DummyClassifier(strategy="prior", random_state=seed) if experiment == "E0m_DUMMY" else
                     LogisticRegression(C=1, solver="lbfgs", max_iter=1000, random_state=seed))
        x_train = np.concatenate((train.x_base, train.x_exp), axis=1) if with_brand else train.x_base
        x_val = np.concatenate((val.x_base, val.x_exp), axis=1) if with_brand else val.x_base
        started = time.perf_counter()
        estimator.fit(x_train, train.y)
        duration = time.perf_counter() - started
        probabilities = estimator.predict_proba(x_val)[:, 1]
        params = estimator.coef_.size + estimator.intercept_.size if hasattr(estimator, "coef_") else 0
        arguments = {"estimator": type(estimator).__name__, "params": estimator.get_params(),
                     "sklearn_version": sklearn.__version__}
        meta_path = output / "histories" / f"{name}_metadata.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({
            "experiment_name": experiment, "run": name, "fold": fold, "seed": seed,
            "in_base": train.in_base, "in_exp": train.in_exp, "exp_columns": train.exp_columns,
            "in_exp_used": train.in_exp if with_brand else 0, "num_trainable_params": params,
            "training_time_seconds": duration, "hyperparameters": arguments,
        }, indent=2), encoding="utf-8")
        details = {"args": arguments, "metadata_path": str(meta_path.relative_to(output)),
                   "training_time_seconds": duration}

    prediction_path = output / "predictions" / f"{name}_predictions.csv"
    predictions = pd.DataFrame({
        "product_id": val.product_id, "y_true": val.y.astype(int), "y_prob": probabilities.astype(np.float64),
        "experiment": experiment, "seed": seed, "split": val.name,
    }, columns=config.PREDICTION_COLUMNS)
    save_predictions(predictions, prediction_path)
    details["prediction_path"] = str(prediction_path.relative_to(output))
    return details


def run(output: Path, jobs: int) -> None:
    commit = require_clean_checkout()
    protocol_commit, protocol = read_protocol()
    seeds = protocol["seeds"]
    train_config = TrainConfig(weight_decay=protocol["weight_decay"])
    paths = {fold: p1_fold_paths(fold) for fold in range(config.N_FOLDS)}
    hashes = {fold: _input_hashes(csvs) for fold, csvs in paths.items()}
    output.mkdir(parents=True, exist_ok=True)
    if (output / "registry.csv").exists():
        raise FileExistsError(f"Escolha uma pasta nova para a execução: {output}")
    rows = {}
    order = (*MLPS, *BASELINES)
    with ProcessPoolExecutor(max_workers=jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = {
            pool.submit(fit_run, experiment, fold, seed, hashes[fold], output,
                        train_config, protocol["dropout"]): (experiment, fold, seed)
            for fold, experiment, seed in product(range(config.N_FOLDS), order, seeds)
        }
        for count, future in enumerate(as_completed(futures), start=1):
            experiment, fold, seed = futures[future]
            details = future.result()
            details["args"] = json.dumps({**details["args"], "jobs": jobs, "output_dir": str(output)}, sort_keys=True)
            rows[experiment, fold, seed] = {
                **details, "experiment": experiment, "fold": fold, "seed": seed, "split": "val",
                "torch_version": str(torch.__version__), "python_version": platform.python_version(),
                "git_commit": commit, "git_dirty": False, "protocol_commit": protocol_commit,
                "train_csv": paths[fold]["train"].relative_to(config.ROOT).as_posix(),
                "val_csv": paths[fold]["val"].relative_to(config.ROOT).as_posix(),
                "train_sha256": hashes[fold][0], "val_sha256": hashes[fold][1],
            }
            _write_registry(output / "registry.csv", rows)
            if count % 25 == 0 or count == len(futures):
                print(f"{count}/{len(futures)} registros de validação.", flush=True)
    if require_clean_checkout() != commit:
        raise RuntimeError("O commit de execução mudou durante o treino.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs deve ser positivo.")
    output = args.output_dir.resolve()
    if output.is_relative_to(config.ROOT):
        parser.error("Use uma pasta de saída fora do worktree de execução.")
    run(output, args.jobs)


if __name__ == "__main__":
    main()
