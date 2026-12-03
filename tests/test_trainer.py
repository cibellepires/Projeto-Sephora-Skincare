"""Testes do Trainer: reprodutibilidade, early stopping, checkpoint, histórico, predição e CLI."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src import config
from src.models.mlp import BaseFusionMLP, MLPEarlyFusion
from src.training import train_model_fixed
from src.training.data import SplitData, split_from_frame, splits_from_frames
from src.training.synthetic import make_synthetic_frames
from src.training.trainer import (HISTORY_COLUMNS, EarlyStopping, TrainConfig, Trainer, load_checkpoint,
                                  predict_from_checkpoint, predict_proba, predict_split, save_predictions,
                                  set_seed, train_model)

ROOT = Path(__file__).resolve().parents[1]
FAST = TrainConfig(max_epochs=6, patience=3, batch_size=32)


# --------------------------------------------------------------------- dados
def test_split_separates_experimental_feature(splits):
    tr = splits["train"]
    assert tr.exp_columns == [config.EXPERIMENTAL_FEATURE]
    assert config.EXPERIMENTAL_FEATURE not in tr.base_columns
    assert not set(config.NON_FEATURE_COLUMNS) & set(tr.base_columns)
    assert tr.x_base.shape == (len(tr), tr.in_base) and tr.x_exp.shape == (len(tr), 1)
    assert splits["val"].base_columns == tr.base_columns == splits["test"].base_columns


def test_val_columns_reordered_to_train_order_and_mismatch_rejected():
    frames = make_synthetic_frames(n_train=50, n_val=20, n_test=10)
    tr = split_from_frame(frames["train"], "train")
    shuffled = frames["val"][frames["val"].columns[::-1]]
    va = split_from_frame(shuffled, "val", base_columns=tr.base_columns)
    np.testing.assert_array_equal(va.x_base, split_from_frame(frames["val"], "val").x_base)
    with pytest.raises(ValueError):
        split_from_frame(frames["val"].drop(columns=tr.base_columns[0]), "val", base_columns=tr.base_columns)


def test_split_validation_errors():
    frames = make_synthetic_frames(n_train=20, n_val=10, n_test=10)
    bad = frames["train"].copy()
    bad.loc[0, config.EXPERIMENTAL_FEATURE] = np.nan
    with pytest.raises(ValueError):
        split_from_frame(bad, "train")
    with pytest.raises(KeyError):
        split_from_frame(frames["train"].drop(columns=config.EXPERIMENTAL_FEATURE), "train")
    with pytest.raises(ValueError):
        split_from_frame(frames["train"], "dev")


# --------------------------------------------------------------- early stopping
def test_early_stopping_logic():
    es = EarlyStopping(patience=2)
    assert es.step(1.0, 1) and es.step(0.9, 2)
    assert not es.step(0.95, 3) and not es.should_stop
    assert not es.step(0.9, 4) and es.should_stop  # empate não conta como melhora
    assert es.best == 0.9 and es.best_epoch == 2


def test_early_stopping_stops_after_patience(splits, tmp_path):
    cfg = TrainConfig(lr=0.0, weight_decay=0.0, max_epochs=50, patience=4)  # val_loss constante
    res = train_model("E1", splits["train"], splits["val"], seed=1, train_config=cfg, output_dir=tmp_path)
    assert res.metadata["best_epoch"] == 1
    assert res.metadata["epochs_trained"] == 1 + 4
    assert res.metadata["stopped_early"] is True
    assert len(res.history) == 5


def test_max_epochs_respected(splits, tmp_path):
    cfg = TrainConfig(max_epochs=3, patience=100)
    res = train_model("E2", splits["train"], splits["val"], seed=1, train_config=cfg, output_dir=tmp_path)
    assert res.metadata["epochs_trained"] == 3 and res.metadata["stopped_early"] is False


def test_fixed_epochs_run_all_epochs_and_save_final_artifacts(splits, tmp_path):
    train = splits["train"]
    cfg = TrainConfig(lr=0.0, max_epochs=4, patience=1, batch_size=32, device="cpu")
    res = train_model_fixed("E2", train, seed=42, train_config=cfg, output_dir=tmp_path)

    assert res.history["epoch"].tolist() == [1, 2, 3, 4]
    assert res.history["train_loss"].nunique() == 1
    assert "val_loss" not in res.history
    assert res.checkpoint_path == tmp_path / "checkpoints" / "E2_seed42_fixed" / "final_model.pt"
    loaded, checkpoint = load_checkpoint(res.checkpoint_path)
    assert checkpoint["epoch"] == cfg.max_epochs
    expected_steps = cfg.max_epochs * ((len(train) + cfg.batch_size - 1) // cfg.batch_size)
    optimizer_states = checkpoint["optimizer_state_dict"]["state"].values()
    assert {state["step"].item() for state in optimizer_states} == {expected_steps}
    np.testing.assert_array_equal(predict_proba(res.model, train), predict_proba(loaded, train))

    pd.testing.assert_frame_equal(pd.read_csv(res.history_path), res.history)
    assert res.history_path.with_suffix(".json").is_file()
    metadata = json.loads(res.metadata_path.read_text(encoding="utf-8"))
    assert metadata["epochs_trained"] == cfg.max_epochs
    assert metadata["stopped_early"] is False
    assert metadata["final_train_loss"] == pytest.approx(res.history["train_loss"].iloc[-1])
    assert "n_val" not in metadata


def test_fixed_epochs_reproducible_by_seed(splits, tmp_path):
    cfg = TrainConfig(max_epochs=3, device="cpu")
    kwargs = {"train_config": cfg, "model_kwargs": {"dropout": 0.2}, "output_dir": tmp_path}
    a = train_model_fixed("E2", splits["train"], seed=42, tag="a", **kwargs)
    b = train_model_fixed("E2", splits["train"], seed=42, tag="b", **kwargs)
    c = train_model_fixed("E2", splits["train"], seed=7, tag="c", **kwargs)

    pd.testing.assert_frame_equal(a.history.drop(columns="epoch_time_seconds"),
                                  b.history.drop(columns="epoch_time_seconds"))
    for name, weights in a.model.state_dict().items():
        assert torch.equal(weights, b.model.state_dict()[name]), name
    assert not np.allclose(a.history["train_loss"], c.history["train_loss"])


# --------------------------------------------------------------- reprodutibilidade
def test_same_seed_same_weights_and_losses(splits, tmp_path):
    cfg = TrainConfig(max_epochs=4, patience=10, batch_size=32)
    kw = {"dropout": 0.2}
    a = train_model("E2", splits["train"], splits["val"], 42, cfg, kw, tmp_path / "a")
    b = train_model("E2", splits["train"], splits["val"], 42, cfg, kw, tmp_path / "b")
    pd.testing.assert_frame_equal(a.history.drop(columns="epoch_time_seconds"),
                                  b.history.drop(columns="epoch_time_seconds"))
    for (k, va), (_, vb) in zip(a.model.state_dict().items(), b.model.state_dict().items()):
        assert torch.equal(va, vb), k
    c = train_model("E2", splits["train"], splits["val"], 7, cfg, kw, tmp_path / "c")
    assert not np.allclose(a.history["val_loss"], c.history["val_loss"])


def test_set_seed_controls_init():
    set_seed(3)
    a = MLPEarlyFusion(5)
    set_seed(3)
    b = MLPEarlyFusion(5)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))


# --------------------------------------------------------------- artefatos
def test_checkpoint_history_and_metadata(splits, tmp_path):
    res = train_model("E2", splits["train"], splits["val"], 5, FAST, {"dropout": 0.1}, tmp_path, tag="t")
    assert res.checkpoint_path == tmp_path / "checkpoints" / "E2_t_seed5" / "best_model.pt"

    ckpt = torch.load(res.checkpoint_path, weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "epoch", "val_loss", "config", "seed"):
        assert key in ckpt
    assert ckpt["seed"] == 5 and ckpt["epoch"] == res.best_epoch
    assert ckpt["val_loss"] == pytest.approx(res.history["val_loss"].min())
    assert ckpt["config"]["lr"] == FAST.lr and ckpt["config"]["model_hparams"]["dropout"] == 0.1

    hist = pd.read_csv(res.history_path)
    assert list(hist.columns) == HISTORY_COLUMNS
    np.testing.assert_allclose(hist["generalization_gap"], hist["val_loss"] - hist["train_loss"])
    assert res.history_path.with_suffix(".json").exists()
    assert hist["is_best"].sum() >= 1 and int(hist.loc[hist["is_best"], "epoch"].max()) == res.best_epoch

    meta = json.loads(res.metadata_path.read_text(encoding="utf-8"))
    for key in ("num_trainable_params", "best_epoch", "best_val_loss", "epochs_trained",
                "training_time_seconds", "seed", "experiment_name", "hyperparameters"):
        assert key in meta
    assert meta["num_trainable_params"] == res.model.num_trainable_params()


def test_model_returned_has_best_weights_and_checkpoint_roundtrip(splits, tmp_path):
    cfg = TrainConfig(max_epochs=12, patience=12)
    res = train_model("E2", splits["train"], splits["val"], 0, cfg, output_dir=tmp_path)
    p_trained = predict_proba(res.model, splits["val"])
    model, ckpt = load_checkpoint(res.checkpoint_path)  # reconstrói pelo registro
    np.testing.assert_allclose(predict_proba(model, splits["val"]), p_trained, rtol=1e-6)
    # a val_loss do modelo devolvido é a melhor do histórico (não a da última época)
    y = splits["val"].y
    ll = -np.mean(y * np.log(p_trained) + (1 - y) * np.log(1 - p_trained))
    assert ll == pytest.approx(res.best_val_loss, rel=1e-4)


# --------------------------------------------------------------- predição / teste
def test_predictions_standard_format(splits, tmp_path):
    res = train_model("E1", splits["train"], splits["val"], 2, FAST, output_dir=tmp_path)
    df = predict_from_checkpoint(res.checkpoint_path, [splits["val"], splits["test"]])
    assert list(df.columns) == config.PREDICTION_COLUMNS
    assert set(df["split"]) == {"val", "test"} and set(df["experiment"]) == {"E1"} and set(df["seed"]) == {2}
    assert df["y_prob"].between(0, 1).all() and set(df["y_true"]) <= {0, 1}
    assert len(df) == len(splits["val"]) + len(splits["test"])
    out = save_predictions(df, tmp_path / "p.csv")
    pd.testing.assert_frame_equal(pd.read_csv(out), df, check_dtype=False)
    with pytest.raises(ValueError):
        save_predictions(df.drop(columns="seed"), tmp_path / "bad.csv")
    one = predict_split(res.model, splits["test"], "E1", 2)
    assert (one["product_id"].to_numpy() == splits["test"].product_id).all()


def test_test_split_is_refused_in_training(splits, tmp_path):
    for train, val in ((splits["test"], splits["val"]), (splits["train"], splits["test"])):
        with pytest.raises(ValueError, match="test"):
            train_model("E1", train, val, 0, FAST, output_dir=tmp_path)


def test_fixed_epochs_refuses_test_split(splits, tmp_path):
    with pytest.raises(ValueError, match="test"):
        train_model_fixed("E1", splits["test"], 0, FAST, output_dir=tmp_path)
    assert not list(tmp_path.iterdir())


# --------------------------------------------------------------- reuso por P4
def test_trainer_works_with_custom_additive_model(splits, tmp_path):
    """Modelo no estilo E4 (não registrado) treinado pelo mesmo Trainer."""

    class Additive(BaseFusionMLP):
        def __init__(self, in_base, in_exp=1):
            super().__init__(in_base, in_exp)
            self.base = nn.Sequential(nn.Linear(in_base, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                                      nn.Linear(32, 1))
            self.exp = nn.Linear(in_exp, 1)

        def forward(self, x_base, x_exp=None):
            return (self.base(x_base) + self.exp(self._require_exp(x_exp))).squeeze(-1)

    set_seed(0)
    model = Additive(splits["train"].in_base)
    res = Trainer(model, "E4_TEST", 0, FAST, tmp_path).fit(splits["train"], splits["val"])
    assert res.checkpoint_path.exists()
    assert res.metadata["hyperparameters"]["model_class"] == "Additive"
    loaded, _ = load_checkpoint(res.checkpoint_path, Additive(splits["train"].in_base))
    np.testing.assert_allclose(predict_proba(loaded, splits["val"]), predict_proba(res.model, splits["val"]),
                               rtol=1e-6)


# --------------------------------------------------------------- CLI
def test_cli_smoke_e1_e2(tmp_path):
    cmd = [sys.executable, str(ROOT / "scripts" / "run_e1_e2.py"), "--synthetic", "--experiment", "both",
           "--seed", "1", "2", "--epochs", "3", "--patience", "2", "--dropout", "0.1", "--output-dir",
           str(tmp_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert proc.returncode == 0, proc.stderr
    for exp in ("E1", "E2"):
        for seed in (1, 2):
            run = f"{exp}_synthetic_seed{seed}"
            assert (tmp_path / "checkpoints" / run / "best_model.pt").exists()
            assert (tmp_path / "histories" / f"{run}_history.csv").exists()
            preds = pd.read_csv(tmp_path / "predictions" / f"{run}_predictions.csv")
            assert list(preds.columns) == config.PREDICTION_COLUMNS
            assert set(preds["split"]) == {"train", "val", "test"}


def test_cli_requires_data_source():
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_e1_e2.py")], capture_output=True,
                          text=True, cwd=ROOT)
    assert proc.returncode != 0
