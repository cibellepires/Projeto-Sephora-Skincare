"""Ajuste fixo e previsão do teste reservado para as MLPs da etapa 10b."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.run_p5_marca import BASELINES, BRAND_PREFIX, MLPS, matched_width, read_protocol
from scripts.run_p5_v2 import require_clean_checkout
from src import config
from src.experiments.run_experiments import _write_registry
from src.training import TrainConfig, load_checkpoint, predict_split, save_predictions, split_from_frame, train_model_fixed
from src.training.data import read_p1_csv

REPORT_PATH = "docs/p5_marca.md"
CV_REGISTRY_PATH = "results/p5_marca/registry.csv"
FINAL_FOLD = -1
MEAN_SEED = -1


def committed_cv(output: Path, protocol_commit: str, seeds: list[int]) -> tuple[str, pd.DataFrame]:
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", REPORT_PATH], cwd=config.ROOT, text=True,
    ).strip()
    if not commit:
        raise RuntimeError("O relatório da etapa 10b deve estar commitado antes da previsão.")
    snapshot = subprocess.check_output(["git", "show", f"{commit}:{CV_REGISTRY_PATH}"], cwd=config.ROOT)
    cv = pd.read_csv(BytesIO(snapshot), keep_default_na=False)
    current = pd.read_csv(output / "registry.csv", keep_default_na=False)
    keys = ["experiment", "fold", "seed"]
    expected = set(product((*MLPS, *BASELINES), range(config.N_FOLDS), seeds))
    if (not current.equals(cv) or len(cv) != len(expected) or not cv["split"].eq("val").all()
            or not cv["git_dirty"].eq(False).all() or not cv["protocol_commit"].eq(protocol_commit).all()
            or set(cv[keys].itertuples(index=False, name=None)) != expected):
        raise ValueError("O registro local deve corresponder à CV da etapa 10b commitada, sem uma rodada final anterior.")
    return commit, cv


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata_path(path: Path, output: Path) -> str:
    return path.relative_to(output).as_posix()


def run(output: Path) -> None:
    commit = require_clean_checkout()
    protocol_commit, protocol = read_protocol()
    seeds = protocol["seeds"]
    cv_commit, cv = committed_cv(output, protocol_commit, seeds)
    if protocol["aggregation"] != "arithmetic_mean_probability":
        raise ValueError("A agregação do protocolo v2 deve ser uma média aritmética de probabilidades.")
    print(f"Protocolo {protocol_commit[:7]} e etapa 10b {cv_commit[:7]} verificados.", flush=True)

    train_path = config.DATA_PROCESSED / "treino_com_preco_padronizado.csv"
    train_hash = sha256(train_path)
    train_frame = read_p1_csv(train_path)
    brand_columns = [column for column in train_frame.columns if column.startswith(BRAND_PREFIX)]
    if not brand_columns:
        raise ValueError("O bloco global de marca está ausente.")
    train = split_from_frame(train_frame, "train", exp_columns=brand_columns)
    if (len(train) != 2109 or len(set(train.product_id)) != len(train)
            or config.EXPERIMENTAL_FEATURE not in train.base_columns or sha256(train_path) != train_hash):
        raise ValueError("A matriz global de desenvolvimento diverge da entrada esperada.")

    if list((output / "predictions").glob("*_final_*_predictions.csv")):
        raise FileExistsError("Já há previsões finais na pasta de saída.")
    torch.set_num_threads(1)
    train_config = TrainConfig(max_epochs=protocol["epochs"], weight_decay=protocol["weight_decay"])
    fits = {}
    context = {"protocol_commit": protocol_commit, "stage_10b_commit": cv_commit, "train_sha256": train_hash}
    for experiment in MLPS:
        kwargs = {"dropout": protocol["dropout"]}
        if experiment == "E4m_cap":
            kwargs["exp_hidden_size"] = matched_width(train.in_exp)
        for seed in seeds:
            result = train_model_fixed(
                experiment, train, seed, train_config, kwargs, output_dir=output, tag="final",
                extra_metadata={**context, "in_exp_used": 0 if experiment == "E1m" else train.in_exp},
            )
            fits[experiment, seed] = (result.checkpoint_path, result.history_path, result.metadata_path, result.metadata)
        print(f"{experiment}: {len(seeds)} checkpoints da época {protocol['epochs']}.", flush=True)

    early_count = fits["E2m", seeds[0]][3]["num_trainable_params"]
    matched_count = fits["E4m_cap", seeds[0]][3]["num_trainable_params"]
    if abs(matched_count - early_count) > (train.in_exp + 2) / 2:
        raise ValueError("O controle de capacidade não corresponde à matriz global.")
    if require_clean_checkout() != commit:
        raise RuntimeError("O commit de treino mudou antes da previsão.")

    test_path = config.DATA_PROCESSED / "teste_com_preco_padronizado.csv"
    test_hash = sha256(test_path)
    test = split_from_frame(read_p1_csv(test_path), "test", exp_columns=brand_columns, base_columns=train.base_columns)
    if (len(test) != 528 or len(set(test.product_id)) != len(test)
            or set(test.product_id) & set(train.product_id) or sha256(test_path) != test_hash):
        raise ValueError("A matriz global de teste diverge da entrada esperada.")

    rows = {(row["experiment"], row["fold"], row["seed"]): row for row in cv.to_dict("records")}
    common = {
        "fold": FINAL_FOLD, "split": "test", "git_commit": commit, "git_dirty": False,
        "torch_version": str(torch.__version__), "python_version": platform.python_version(),
        "protocol_commit": protocol_commit, "train_sha256": train_hash, "test_sha256": test_hash,
        "train_csv": train_path.relative_to(config.ROOT).as_posix(),
        "test_csv": test_path.relative_to(config.ROOT).as_posix(),
    }

    def save(experiment: str, seed: int, name: str, predictions: pd.DataFrame, args: dict, **details) -> None:
        path = output / "predictions" / f"{name}_predictions.csv"
        save_predictions(predictions, path)
        rows[experiment, FINAL_FOLD, seed] = {
            **common, **details, "experiment": experiment, "seed": seed, "prediction_path": metadata_path(path, output),
            "args": json.dumps({**args, "stage_10b_commit": cv_commit}, sort_keys=True),
        }

    for experiment in MLPS:
        seed_predictions = []
        for seed in seeds:
            checkpoint, history, metadata, run_meta = fits[experiment, seed]
            model, _ = load_checkpoint(checkpoint)
            predictions = predict_split(model, test, experiment, seed)
            predictions["y_prob"] = predictions["y_prob"].astype(np.float64)
            save(experiment, seed, run_meta["run"], predictions, run_meta["hyperparameters"],
                 checkpoint_path=metadata_path(checkpoint, output), history_path=metadata_path(history, output),
                 metadata_path=metadata_path(metadata, output),
                 training_time_seconds=run_meta["training_time_seconds"])
            seed_predictions.append(predictions)
        average = np.mean([frame["y_prob"].to_numpy() for frame in seed_predictions], axis=0, dtype=np.float64)
        ensemble = seed_predictions[0].assign(y_prob=average, seed=MEAN_SEED)
        save(experiment, MEAN_SEED, f"{experiment}_final_ensemble", ensemble, {
            "aggregation": protocol["aggregation"], "seeds": seeds, "epochs": protocol["epochs"],
            "dropout": protocol["dropout"], "weight_decay": protocol["weight_decay"],
            "classification_threshold": protocol["classification_threshold"],
        })
    _write_registry(output / "registry.csv", rows)
    print(f"{len(fits)} previsões por seed e {len(MLPS)} médias. Marca global: {train.in_exp} colunas.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(config.ROOT):
        parser.error("Use a pasta de saída da etapa 10b fora do worktree de execução.")
    run(output)


if __name__ == "__main__":
    main()
