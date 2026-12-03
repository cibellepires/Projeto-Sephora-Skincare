"""Etapa 10a. Grade estendida e CV v2 exclusivamente em desenvolvimento."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

from src import config
from src.experiments.run_experiments import EXPERIMENTS, _input_hashes, _train_run, run_experiments
from src.training import TrainConfig, p1_fold_paths, run_name

SEED = 42
V1 = (0.0, 0.01)
CURRENT = (0.2, 1.0)
GRID = tuple(product((0.2, 0.5), (1.0, 3.0, 10.0)))
OUTPUT = config.ROOT / ".venv" / "p5_v2"


def require_clean_checkout() -> str:
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=config.ROOT, text=True,
    ).strip()
    if status:
        raise RuntimeError("Execute a etapa 10a em uma árvore Git limpa.")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.ROOT, text=True).strip()


def train_config(weight_decay: float) -> TrainConfig:
    return TrainConfig(weight_decay=weight_decay)


def grid_workdir(dropout: float, weight_decay: float):
    return OUTPUT / f"dropout{dropout}_decay{weight_decay}"


def fold_predictions(experiment: str, dropout: float, weight_decay: float, folds: dict) -> pd.DataFrame:
    frames = []
    for fold, expected in folds.items():
        name = run_name(experiment, SEED, tag=f"fold{fold:02d}")
        path = grid_workdir(dropout, weight_decay) / "predictions" / f"{name}_predictions.csv"
        frame = pd.read_csv(path).set_index("product_id").sort_index()
        if not (frame.index.equals(expected.index) and frame["y_true"].eq(expected).all()
                and frame["y_prob"].between(0, 1).all() and frame["split"].eq("val").all()
                and frame["experiment"].eq(experiment).all() and frame["seed"].eq(SEED).all()):
            raise ValueError(f"Previsões inválidas no fold {fold:02d} para {experiment}.")
        frames.append(frame)
    return pd.concat(frames, verify_integrity=True)


def run_grid(jobs: int, commit: str) -> dict:
    previous = pd.read_csv(config.RESULTS / "analysis" / "p5_grade_hparams.csv")
    by_key = previous.set_index(["experiment", "dropout", "weight_decay"], verify_integrity=True)
    if not (previous["seed"].eq(SEED).all() and previous["n_folds"].eq(config.N_FOLDS).all()
            and previous["n_products"].eq(2109).all()):
        raise ValueError("A grade anterior diverge do desenho da etapa 10a.")
    hashes = {fold: _input_hashes(p1_fold_paths(fold)) for fold in range(config.N_FOLDS)}
    fresh = [setting for setting in GRID if setting[1] != 1.0]
    with ProcessPoolExecutor(max_workers=jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = {
            pool.submit(_train_run, experiment, fold, SEED, hashes[fold], grid_workdir(dropout, decay),
                        train_config(decay), {"dropout": dropout}): (experiment, fold, dropout, decay)
            for fold, (dropout, decay), experiment in product(range(config.N_FOLDS), fresh, EXPERIMENTS)
        }
        for count, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:
                raise RuntimeError(f"Falha em {futures[future]}.") from exc
            if count % 20 == 0:
                print(f"Grade: {count}/{len(futures)} novos treinos.", flush=True)

    products = pd.read_csv(config.DOCS_DIR / "folds_desenvolvimento.csv")
    if not products["product_id"].is_unique or set(products["fold"]) != set(range(config.N_FOLDS)):
        raise ValueError("Manifesto de desenvolvimento inválido.")
    folds = {index: group.set_index("product_id")["y"].sort_index() for index, group in products.groupby("fold")}
    rows = []
    for (dropout, decay), experiment in product(GRID, EXPERIMENTS):
        if decay == 1.0:
            prior = by_key.loc[experiment, dropout, decay]
            auc, loss = prior["auc_oof"], prior["log_loss_oof"]
            source = "etapa_7"
        else:
            predictions = fold_predictions(experiment, dropout, decay, folds)
            auc = roc_auc_score(predictions["y_true"], predictions["y_prob"])
            loss = log_loss(predictions["y_true"], predictions["y_prob"], labels=[0, 1])
            source = "etapa_10a"
        old = by_key.loc[experiment, *V1]
        current = by_key.loc[experiment, *CURRENT]
        rows.append({
            "experiment": experiment, "dropout": dropout, "weight_decay": decay, "seed": SEED,
            "n_folds": len(folds), "n_products": len(products), "source": source,
            "auc_oof": auc, "log_loss_oof": loss,
            "delta_auc_vs_v1": auc - old["auc_oof"], "delta_log_loss_vs_v1": loss - old["log_loss_oof"],
            "delta_auc_vs_current": auc - current["auc_oof"],
            "delta_log_loss_vs_current": loss - current["log_loss_oof"],
        })
    table = pd.DataFrame(rows)
    table["improves_both_vs_v1"] = table["delta_auc_vs_v1"].gt(0) & table["delta_log_loss_vs_v1"].lt(0)
    table["improves_both_vs_current"] = (
        table["delta_auc_vs_current"].gt(0) & table["delta_log_loss_vs_current"].lt(0)
    )
    grouped = table.groupby(["dropout", "weight_decay"])
    summary = grouped.agg(
        auc_oof_mean=("auc_oof", "mean"), log_loss_oof_mean=("log_loss_oof", "mean"),
        improves_all_vs_v1=("improves_both_vs_v1", "all"),
        improves_all_vs_current=("improves_both_vs_current", "all"),
    )
    if not summary.loc[CURRENT, "improves_all_vs_v1"]:
        raise ValueError("A configuração da etapa 7 precisa melhorar as duas métricas nas quatro arquiteturas.")
    eligible = summary.loc[summary["improves_all_vs_v1"] & summary["improves_all_vs_current"]]
    chosen = CURRENT if eligible.empty else eligible.sort_values(
        ["auc_oof_mean", "log_loss_oof_mean"], ascending=[False, True],
    ).index[0]
    table["selected"] = table["dropout"].eq(chosen[0]) & table["weight_decay"].eq(chosen[1])
    table.to_csv(OUTPUT / "p5_grade_hparams_ext.csv", index=False)
    choice = {"dropout": float(chosen[0]), "weight_decay": float(chosen[1]), "source_commit": commit}
    (OUTPUT / "choice.json").write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(), flush=True)
    print(json.dumps(choice), flush=True)
    return choice


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["grid", "cv"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs deve ser positivo.")
    commit = require_clean_checkout()
    if args.stage == "grid":
        run_grid(args.jobs, commit)
        return
    choice = json.loads((OUTPUT / "choice.json").read_text(encoding="utf-8"))
    if choice["source_commit"] != commit:
        raise ValueError("A seleção e a CV v2 devem partir do mesmo commit de código.")
    registry = run_experiments(
        output_dir=OUTPUT / "cv", jobs=args.jobs,
        train_config=train_config(choice["weight_decay"]), model_kwargs={"dropout": choice["dropout"]},
    )
    if len(registry) != 200 or registry["git_dirty"].any() or not registry["split"].eq("val").all():
        raise ValueError("Registro da CV v2 inválido.")
    print(f"{len(registry)} treinos com git_dirty=False.", flush=True)


if __name__ == "__main__":
    main()
