"""Executor único de E1–E4 com múltiplas seeds; salva previsões, históricos, tempo e nº de parâmetros.

Responsável: P5 — Giovana Faleiro

Uso: python -m src.experiments.run_experiments --seeds 42 123 2024 7 99 --jobs 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import torch

from src import config
from src.training import TrainConfig, load_p1_fold, p1_fold_paths, predict_split, save_predictions, train_model

EXPERIMENTS = ("E1", "E2", "E3", "E4")
REGISTRY_COLUMNS = [
    "experiment", "fold", "seed", "args", "torch_version", "python_version", "git_commit", "git_dirty",
    "train_csv", "val_csv", "train_sha256", "val_sha256", "split", "test_csv", "test_sha256",
    "protocol_commit", "prediction_path", "checkpoint_path", "history_path", "metadata_path",
    "training_time_seconds",
]


def _input_hashes(paths: dict[str, Path]) -> tuple[str, str]:
    return tuple(hashlib.sha256(paths[split].read_bytes()).hexdigest() for split in ("train", "val"))


@lru_cache(maxsize=1)
def _load_fold(fold: int, hashes: tuple[str, str]):
    paths = p1_fold_paths(fold)
    if _input_hashes(paths) != hashes:
        raise ValueError(f"Os CSVs do fold {fold:02d} mudaram desde o início da execução.")
    splits = load_p1_fold(fold)
    if _input_hashes(paths) != hashes:
        raise ValueError(f"Os CSVs do fold {fold:02d} mudaram durante a leitura.")
    return splits


def _train_run(experiment: str, fold: int, seed: int, hashes: tuple[str, str],
               output_dir: Path, train_config: TrainConfig, model_kwargs: dict) -> None:
    splits = _load_fold(fold, hashes)
    result = train_model(
        experiment, splits["train"], splits["val"], seed, train_config, model_kwargs,
        output_dir=output_dir, tag=f"fold{fold:02d}", extra_metadata={"fold": fold},
    )
    predictions = predict_split(result.model, splits["val"], experiment, seed)
    save_predictions(predictions, output_dir / "predictions" / f"{result.metadata['run']}_predictions.csv")


def _write_registry(path: Path, rows: dict) -> pd.DataFrame:
    registry = pd.DataFrame([rows[key] for key in sorted(rows)], columns=REGISTRY_COLUMNS)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        registry.to_csv(temporary_path, index=False, encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return registry


def _git_info() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                     cwd=config.ROOT, text=True)
    return commit, bool(status.strip())


def run_experiments(seeds: Sequence[int] = tuple(config.SEEDS), output_dir: Path | str = config.RESULTS,
                    jobs: int = 1, *, train_config: TrainConfig | None = None,
                    model_kwargs: dict | None = None) -> pd.DataFrame:
    """Treina E1–E4 nos 10 folds de desenvolvimento e retorna o registro das execuções concluídas."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Forneça seeds distintas no intervalo de 0 a 2³²−1.")
    if jobs < 1:
        raise ValueError("jobs deve ser >= 1.")

    output_dir = Path(output_dir).resolve()
    train_config = train_config or TrainConfig()
    model_kwargs = {"dropout": config.DROPOUT, **(model_kwargs or {})}
    commit, dirty = _git_info()
    paths = {fold: p1_fold_paths(fold) for fold in range(config.N_FOLDS)}
    hashes = {fold: _input_hashes(csv_paths) for fold, csv_paths in paths.items()}
    arguments = json.dumps({
        "seeds": seeds,
        "output_dir": str(output_dir),
        "jobs": jobs,
        "train_config": train_config.to_dict(),
        "model_kwargs": model_kwargs,
    }, sort_keys=True)
    runs = list(product(range(config.N_FOLDS), EXPERIMENTS, seeds))
    output_dir.mkdir(parents=True, exist_ok=True)
    registry_path = output_dir / "registry.csv"
    rows = {}
    if registry_path.exists():
        existing = pd.read_csv(registry_path, dtype={"git_commit": str, "train_sha256": str, "val_sha256": str})
        rows = {(row["experiment"], row["fold"], row["seed"]): row for row in existing.to_dict("records")}
        for fold, experiment, seed in runs:
            rows.pop((experiment, fold, seed), None)
        _write_registry(registry_path, rows)

    def record(experiment: str, fold: int, seed: int) -> None:
        rows[experiment, fold, seed] = {
            "experiment": experiment,
            "fold": fold,
            "seed": seed,
            "split": "val",
            "args": arguments,
            "torch_version": str(torch.__version__),
            "python_version": platform.python_version(),
            "git_commit": commit,
            "git_dirty": dirty,
            "train_csv": str(paths[fold]["train"].relative_to(config.ROOT).as_posix()),
            "val_csv": str(paths[fold]["val"].relative_to(config.ROOT).as_posix()),
            "train_sha256": hashes[fold][0],
            "val_sha256": hashes[fold][1],
        }
        _write_registry(registry_path, rows)

    failures = []
    if jobs == 1:
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        _load_fold.cache_clear()
        try:
            for fold, experiment, seed in runs:
                try:
                    _train_run(experiment, fold, seed, hashes[fold], output_dir, train_config, model_kwargs)
                except Exception as exc:
                    failures.append((experiment, fold, seed, exc))
                else:
                    record(experiment, fold, seed)
        finally:
            _load_fold.cache_clear()
            torch.set_num_threads(previous_threads)
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(runs)), initializer=torch.set_num_threads,
                                 initargs=(1,)) as executor:
            pending = {
                executor.submit(_train_run, experiment, fold, seed, hashes[fold], output_dir, train_config,
                                model_kwargs): (experiment, fold, seed)
                for fold, experiment, seed in runs
            }
            for future in as_completed(pending):
                experiment, fold, seed = pending[future]
                try:
                    future.result()
                except Exception as exc:
                    failures.append((experiment, fold, seed, exc))
                else:
                    record(experiment, fold, seed)

    if failures:
        experiment, fold, seed, cause = failures[0]
        raise RuntimeError(f"{len(failures)} execução(ões) falharam. "
                           f"Primeira falha em {experiment}, fold {fold:02d}, seed {seed}: {cause}") from cause
    return pd.DataFrame([rows[key] for key in sorted(rows)], columns=REGISTRY_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina E1–E4 nos 10 folds de desenvolvimento.")
    parser.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS)
    parser.add_argument("--jobs", type=int, default=1, help="Número de processos de treino em paralelo.")
    args = parser.parse_args()
    run_experiments(args.seeds, args.output_dir, args.jobs)
    print(f"Execuções concluídas: {len(args.seeds) * len(EXPERIMENTS) * config.N_FOLDS}. "
          f"Registro: {args.output_dir / 'registry.csv'}")


if __name__ == "__main__":
    main()
