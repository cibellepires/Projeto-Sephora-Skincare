"""E0: Dummy Classifier e regressão logística.

Responsável: P5 — Giovana Faleiro
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src import config
from src.training import SplitData, load_p1_fold, run_name, save_predictions


def baseline_estimators():
    """Cria os estimadores e indica quais recebem a feature experimental."""
    return (
        ("E0_DUMMY", DummyClassifier(strategy="prior"), False),
        ("E0_LOGREG_COM_PRECO", LogisticRegression(C=1, solver="lbfgs", max_iter=1000), True),
        ("E0_LOGREG_SEM_PRECO", LogisticRegression(C=1, solver="lbfgs", max_iter=1000), False),
    )


def baseline_features(split: SplitData, with_price: bool) -> np.ndarray:
    return np.concatenate((split.x_base, split.x_exp), axis=1) if with_price else split.x_base


def run_baselines(output_dir: Path = config.PREDICTIONS) -> dict[int, float]:
    """Salva as previsões de validação e devolve a ROC-AUC do Dummy por fold."""
    seed = config.SEEDS[0]
    dummy_auc_by_fold = {}

    for fold in range(config.N_FOLDS):
        splits = load_p1_fold(fold)
        train, val = splits["train"], splits["val"]
        for experiment, estimator, with_price in baseline_estimators():
            estimator.fit(baseline_features(train, with_price), train.y)
            probabilities = estimator.predict_proba(baseline_features(val, with_price))[:, 1]
            predictions = pd.DataFrame({
                "product_id": val.product_id,
                "y_true": val.y.astype(int),
                "y_prob": probabilities,
                "experiment": experiment,
                "seed": seed,
                "split": val.name,
            }, columns=config.PREDICTION_COLUMNS)
            run = run_name(experiment, seed, tag=f"fold{fold:02d}")
            save_predictions(predictions, output_dir / f"{run}_predictions.csv")

            if experiment == "E0_DUMMY":
                dummy_auc_by_fold[fold] = roc_auc_score(val.y, probabilities)

    return dummy_auc_by_fold


if __name__ == "__main__":
    for fold, auc in run_baselines().items():
        print(f"fold_{fold:02d} | E0_DUMMY | ROC-AUC {auc:.4f}")
