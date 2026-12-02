"""Executa E1–E4 e as referências E0 nos folds de desenvolvimento da P1."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score,
)

from src import config  # noqa: E402
from src.training import TrainConfig, load_p1_fold, predict_split, save_predictions, train_model  # noqa: E402

P4_SEEDS = (42, 123, 2024)


MLP_EXPERIMENTS = ("E1", "E2", "E3", "E4")


def prediction_metrics(y_true, y_prob) -> dict[str, float]:
    y_pred = y_prob >= config.CLASSIFICATION_THRESHOLD
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob, labels=[0, 1]),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "average_precision": average_precision_score(y_true, y_prob),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def run_fold(fold: int, output_dir: Path) -> list[dict]:
    torch.set_num_threads(1)
    splits = load_p1_fold(fold)
    train, val = splits["train"], splits["val"]
    tag = f"fold{fold:02d}"
    rows = []
    for experiment in MLP_EXPERIMENTS:
        for seed in P4_SEEDS:
            result = train_model(experiment, train, val, seed, TrainConfig(device="cpu", weight_decay=0.01), model_kwargs={"dropout": 0.0},
                                 output_dir=output_dir, tag=tag)
            metadata = result.metadata
            predictions = predict_split(result.model, val, experiment, seed)
            save_predictions(predictions, output_dir / "predictions" / f"{metadata['run']}_predictions.csv")
            train_loss = metadata["train_loss_at_best_epoch"]
            rows.append({
                "fold": fold, "experiment": experiment, "seed": seed, "n_train": len(train), "n_val": len(val),
                "num_trainable_params": metadata["num_trainable_params"], "best_epoch": result.best_epoch,
                "epochs_trained": metadata["epochs_trained"], "train_loss": train_loss,
                "generalization_gap": result.best_val_loss - train_loss,
                "training_time_seconds": metadata["training_time_seconds"],
                **prediction_metrics(predictions.y_true, predictions.y_prob),
            })

    x_train = np.column_stack((train.x_base, train.x_exp))
    x_val = np.column_stack((val.x_base, val.x_exp))
    for name, baseline in (("E0_DUMMY", DummyClassifier(strategy="prior")),
                           ("E0_LOGREG", LogisticRegression(C=1.0, max_iter=2000))):
        start = time.perf_counter()
        baseline.fit(x_train, train.y)
        training_time = time.perf_counter() - start
        y_prob = baseline.predict_proba(x_val)[:, 1]
        seed = P4_SEEDS[0]
        predictions = pd.DataFrame({
            "product_id": val.product_id, "y_true": val.y, "y_prob": y_prob,
            "experiment": name, "seed": seed, "split": val.name,
        })
        save_predictions(predictions, output_dir / "predictions" / f"{name}_{tag}_seed{seed}_predictions.csv")
        rows.append({
            "fold": fold, "experiment": name, "seed": seed, "n_train": len(train), "n_val": len(val),
            "num_trainable_params": x_train.shape[1] + 1 if name == "E0_LOGREG" else 1,
            "training_time_seconds": training_time, **prediction_metrics(val.y, y_prob),
        })
    print(f"{tag} concluído: {len(rows)} execuções", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1, help="número de folds treinados em paralelo")
    args = parser.parse_args()
    if not 1 <= args.jobs <= config.N_FOLDS:
        parser.error(f"--jobs deve estar entre 1 e {config.N_FOLDS}")

    folds = range(config.N_FOLDS)
    if args.jobs == 1:
        fold_rows = [run_fold(fold, args.output_dir) for fold in folds]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_fold, fold, args.output_dir) for fold in folds]
            fold_rows = [future.result() for future in futures]
    metrics = pd.DataFrame(row for rows in fold_rows for row in rows)
    metrics.sort_values(["fold", "experiment", "seed"]).to_csv(args.output_dir / "fold_metrics.csv", index=False)


if __name__ == "__main__":
    main()
