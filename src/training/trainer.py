"""Loop de treino reutilizável: BCEWithLogitsLoss, AdamW, early stopping por Log Loss de validação, checkpoint e histórico.

Responsável: P3 — Felipe Rodrigues

Uso mínimo (qualquer modelo que siga ``forward(x_base, x_exp=None) -> logits (N,)``)::

    from src.training import TrainConfig, train_model, predict_split
    result = train_model("E2", splits["train"], splits["val"], seed=42, config=TrainConfig())
    preds = predict_split(result.model, splits["val"], "E2", 42)

Regras garantidas aqui
----------------------
* Seleção de checkpoint e early stopping **somente** pela Log Loss (BCE) de validação.
* ``Trainer.fit`` recusa partições chamadas ``"test"``: o teste só entra em ``predict_split`` depois do treino.
* ``train_model_fixed`` treina por ``TrainConfig.max_epochs`` épocas, com apenas a partição de treino.
  Salva ``final_model.pt`` e os históricos e metadados em uma execução com sufixo ``_fixed``.
* ``train_loss`` do histórico é a Log Loss no treino **em modo eval** (sem dropout), calculada após cada época,
  para ser diretamente comparável à ``val_loss``; ``generalization_gap = val_loss - train_loss``.
  A média das perdas dos minibatches (modo train) fica em ``train_loss_running``.

Arquivos gerados (``output_dir`` padrão = ``results/``), com ``run = {experimento}[_{tag}]_seed{seed}``::

    {output_dir}/checkpoints/{run}/best_model.pt
    {output_dir}/histories/{run}_history.csv  (+ .json)
    {output_dir}/histories/{run}_metadata.json
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src import config
from src.models.mlp import BaseFusionMLP, build_model, count_trainable_parameters
from src.training.data import SplitData, make_dataloader

HISTORY_COLUMNS = ["epoch", "train_loss", "val_loss", "generalization_gap", "train_loss_running",
                   "is_best", "epoch_time_seconds"]
FIXED_HISTORY_COLUMNS = ["epoch", "train_loss", "train_loss_running", "epoch_time_seconds"]


# --------------------------------------------------------------------------------------
# Reprodutibilidade
# --------------------------------------------------------------------------------------
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fixa ``random``, ``numpy``, ``torch`` (CPU e CUDA) e configura o cuDNN como determinístico."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# --------------------------------------------------------------------------------------
# Configuração e early stopping
# --------------------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """Hiperparâmetros de treino (padrões = regras de integração do projeto)."""

    lr: float = config.LEARNING_RATE
    weight_decay: float = config.WEIGHT_DECAY
    batch_size: int = config.BATCH_SIZE
    max_epochs: int = config.MAX_EPOCHS
    patience: int = config.PATIENCE
    min_delta: float = 0.0  # melhora mínima na val_loss para contar como melhora
    device: str = "auto"
    num_workers: int = 0
    deterministic: bool = True
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.lr < 0 or self.weight_decay < 0 or self.min_delta < 0:
            raise ValueError("lr, weight_decay e min_delta devem ser >= 0.")
        if self.batch_size < 1 or self.max_epochs < 1 or self.patience < 1:
            raise ValueError("batch_size, max_epochs e patience devem ser >= 1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EarlyStopping:
    """Para quando a métrica (menor é melhor) não melhora por ``patience`` épocas seguidas."""

    def __init__(self, patience: int = config.PATIENCE, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best: float = math.inf
        self.best_epoch: int = 0
        self.bad_epochs: int = 0

    def step(self, value: float, epoch: int) -> bool:
        """Registra a métrica da época; retorna ``True`` se for a melhor até agora."""
        if value < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


# --------------------------------------------------------------------------------------
# Resultado e caminhos
# --------------------------------------------------------------------------------------
def run_name(experiment: str, seed: int, tag: Optional[str] = None) -> str:
    return f"{experiment}_{tag}_seed{seed}" if tag else f"{experiment}_seed{seed}"


@dataclass
class TrainResult:
    model: nn.Module  # pesos do checkpoint salvo
    history: pd.DataFrame
    metadata: dict[str, Any]
    checkpoint_path: Path
    history_path: Path
    metadata_path: Path

    @property
    def best_val_loss(self) -> float:
        return float(self.metadata["best_val_loss"])

    @property
    def best_epoch(self) -> int:
        return int(self.metadata["best_epoch"])


# --------------------------------------------------------------------------------------
# Laços auxiliares
# --------------------------------------------------------------------------------------
def _as_loader(data: SplitData | DataLoader, batch_size: int, shuffle: bool, seed: Optional[int],
               num_workers: int) -> DataLoader:
    if isinstance(data, DataLoader):
        return data
    return make_dataloader(data, batch_size=batch_size, shuffle=shuffle, seed=seed, num_workers=num_workers)


def _check_not_test(data: SplitData | DataLoader, role: str) -> None:
    if isinstance(data, SplitData) and data.name == "test":
        raise ValueError(f"Partição 'test' passada como {role}. O teste nunca entra no treino, na validação "
                         "ou na seleção de checkpoint — use predict_split depois do treino.")


@torch.no_grad()
def predict_logits(model: nn.Module, data: SplitData | DataLoader, batch_size: int = 1024,
                   device: Optional[torch.device | str] = None) -> np.ndarray:
    """Logits em modo eval, na ordem original da partição."""
    device = torch.device(device) if device is not None else next(model.parameters()).device
    loader = _as_loader(data, batch_size, shuffle=False, seed=None, num_workers=0)
    model.eval()
    out = [model(xb.to(device), xe.to(device)).reshape(-1).cpu() for xb, xe, _ in loader]
    return torch.cat(out).numpy() if out else np.empty(0, dtype=np.float32)


def predict_proba(model: nn.Module, data: SplitData | DataLoader, batch_size: int = 1024,
                  device: Optional[torch.device | str] = None) -> np.ndarray:
    """Probabilidades ``sigmoid(logit)`` em modo eval."""
    return torch.sigmoid(torch.from_numpy(predict_logits(model, data, batch_size, device))).numpy()


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Log Loss (BCE) exata sobre a partição inteira, em modo eval."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total, n = 0.0, 0
    for xb, xe, y in loader:
        y = y.to(device)
        total += criterion(model(xb.to(device), xe.to(device)).reshape(-1), y).item()
        n += y.numel()
    return total / max(n, 1)


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------
class Trainer:
    """Treina qualquer modelo com ``forward(x_base, x_exp)`` e salva checkpoint/histórico/metadados.

    Para inicialização reprodutível dos pesos, chame :func:`set_seed` **antes** de construir o modelo
    (ou use :func:`train_model`, que já faz isso).
    """

    def __init__(self, model: nn.Module, experiment: str, seed: int, train_config: Optional[TrainConfig] = None,
                 output_dir: Path | str = config.RESULTS, tag: Optional[str] = None,
                 extra_metadata: Optional[dict[str, Any]] = None) -> None:
        self.config = train_config or TrainConfig()
        self.device = resolve_device(self.config.device)
        self.model = model.to(self.device)
        self.experiment = experiment
        self.seed = seed
        self.tag = tag
        self.run = run_name(experiment, seed, tag)
        self.extra_metadata = extra_metadata or {}
        output_dir = Path(output_dir)
        self.checkpoint_path = output_dir / "checkpoints" / self.run / "best_model.pt"
        self.history_path = output_dir / "histories" / f"{self.run}_history.csv"
        self.metadata_path = output_dir / "histories" / f"{self.run}_metadata.json"
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.lr,
                                           weight_decay=self.config.weight_decay)

    # ------------------------------------------------------------------
    def _model_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {"model_class": type(self.model).__name__}
        if isinstance(self.model, BaseFusionMLP):
            info["model_hparams"] = dict(self.model.hparams)
        return info

    def _hyperparameters(self) -> dict[str, Any]:
        return {**self.config.to_dict(), **self._model_info(), "optimizer": "AdamW",
                "loss": "BCEWithLogitsLoss"}

    def _save_checkpoint(self, path: Path, epoch: int, **metrics: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": epoch,
            **metrics,
            "config": self._hyperparameters(),
            "seed": self.seed,
            "experiment": self.experiment,
            "tag": self.tag,
            **self._model_info(),
        }, path)

    @staticmethod
    def _write_history(rows: list[dict[str, Any]], path: Path, columns: list[str]) -> pd.DataFrame:
        history = pd.DataFrame(rows, columns=columns)
        path.parent.mkdir(parents=True, exist_ok=True)
        history.to_csv(path, index=False)
        history.to_json(path.with_suffix(".json"), orient="records", indent=2)
        return history

    @staticmethod
    def _write_metadata(metadata: dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        running, seen = 0.0, 0
        for xb, xe, y in loader:
            xb, xe, y = xb.to(self.device), xe.to(self.device), y.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.criterion(self.model(xb, xe).reshape(-1), y)
            loss.backward()
            self.optimizer.step()
            running += loss.item() * y.numel()
            seen += y.numel()
        return running / max(seen, 1)

    # ------------------------------------------------------------------
    def fit(self, train: SplitData | DataLoader, val: SplitData | DataLoader) -> TrainResult:
        _check_not_test(train, "treino")
        _check_not_test(val, "validação")
        cfg = self.config
        set_seed(self.seed, cfg.deterministic)  # dropout e embaralhamento reprodutíveis
        train_loader = _as_loader(train, cfg.batch_size, True, self.seed, cfg.num_workers)
        train_eval_loader = _as_loader(train, 1024, False, None, 0) if isinstance(train, SplitData) else train
        val_loader = _as_loader(val, 1024, False, None, 0)

        stopper = EarlyStopping(cfg.patience, cfg.min_delta)
        rows: list[dict[str, Any]] = []
        start = time.perf_counter()
        epoch = 0
        for epoch in range(1, cfg.max_epochs + 1):
            t0 = time.perf_counter()
            train_loss_running = self._train_epoch(train_loader)

            train_loss = evaluate_loss(self.model, train_eval_loader, self.device)
            val_loss = evaluate_loss(self.model, val_loader, self.device)
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"val_loss não finita na época {epoch} ({self.run}).")
            improved = stopper.step(val_loss, epoch)
            if improved:
                self._save_checkpoint(self.checkpoint_path, epoch, val_loss=val_loss)
            rows.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                         "generalization_gap": val_loss - train_loss,
                         "train_loss_running": train_loss_running, "is_best": improved,
                         "epoch_time_seconds": time.perf_counter() - t0})
            if cfg.verbose:
                print(f"[{self.run}] época {epoch:3d}  train={train_loss:.4f}  val={val_loss:.4f}"
                      f"{'  *' if improved else ''}")
            if stopper.should_stop:
                break
        training_time = time.perf_counter() - start

        history = self._write_history(rows, self.history_path, HISTORY_COLUMNS)
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        metadata = {
            "experiment_name": self.experiment,
            "run": self.run,
            "tag": self.tag,
            "seed": self.seed,
            "num_trainable_params": count_trainable_parameters(self.model),
            "best_epoch": stopper.best_epoch,
            "best_val_loss": stopper.best,
            "train_loss_at_best_epoch": float(history.loc[history["epoch"] == stopper.best_epoch,
                                                          "train_loss"].iloc[0]),
            "epochs_trained": epoch,
            "stopped_early": stopper.should_stop,
            "training_time_seconds": training_time,
            "hyperparameters": self._hyperparameters(),
            "device": str(self.device),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "checkpoint_path": str(self.checkpoint_path),
            "history_path": str(self.history_path),
            **self._data_metadata(train, val),
            **self.extra_metadata,
        }
        self._write_metadata(metadata, self.metadata_path)
        return TrainResult(self.model, history, metadata, self.checkpoint_path, self.history_path,
                           self.metadata_path)

    def fit_fixed_epochs(self, train: SplitData) -> TrainResult:
        """Executa exatamente ``config.max_epochs`` épocas e salva o estado final."""
        if not isinstance(train, SplitData):
            raise TypeError("fit_fixed_epochs requer uma partição SplitData.")
        _check_not_test(train, "treino")
        cfg = self.config
        run = f"{self.run}_fixed"
        checkpoint_path = self.checkpoint_path.parent.with_name(run) / "final_model.pt"
        history_path = self.history_path.with_name(f"{run}_history.csv")
        metadata_path = self.metadata_path.with_name(f"{run}_metadata.json")
        set_seed(self.seed, cfg.deterministic)
        train_loader = make_dataloader(train, cfg.batch_size, shuffle=True, seed=self.seed,
                                       num_workers=cfg.num_workers)
        train_eval_loader = make_dataloader(train, batch_size=1024)

        rows: list[dict[str, Any]] = []
        start = time.perf_counter()
        for epoch in range(1, cfg.max_epochs + 1):
            t0 = time.perf_counter()
            train_loss_running = self._train_epoch(train_loader)
            train_loss = evaluate_loss(self.model, train_eval_loader, self.device)
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"train_loss não finita na época {epoch} ({run}).")
            rows.append({"epoch": epoch, "train_loss": train_loss, "train_loss_running": train_loss_running,
                         "epoch_time_seconds": time.perf_counter() - t0})
            if cfg.verbose:
                print(f"[{run}] época {epoch:3d}  train={train_loss:.4f}")
        training_time = time.perf_counter() - start

        self._save_checkpoint(checkpoint_path, cfg.max_epochs, train_loss=train_loss)
        history = self._write_history(rows, history_path, FIXED_HISTORY_COLUMNS)
        metadata = {
            "experiment_name": self.experiment,
            "run": run,
            "tag": self.tag,
            "seed": self.seed,
            "num_trainable_params": count_trainable_parameters(self.model),
            "epochs_trained": cfg.max_epochs,
            "stopped_early": False,
            "final_train_loss": train_loss,
            "training_time_seconds": training_time,
            "hyperparameters": self._hyperparameters(),
            "device": str(self.device),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "checkpoint_path": str(checkpoint_path),
            "history_path": str(history_path),
            "n_train": len(train),
            "in_base": train.in_base,
            "in_exp": train.in_exp,
            "exp_columns": train.exp_columns,
            "positive_rate_train": train.positive_rate,
            **self.extra_metadata,
        }
        self._write_metadata(metadata, metadata_path)
        return TrainResult(self.model, history, metadata, checkpoint_path, history_path, metadata_path)

    @staticmethod
    def _data_metadata(train: SplitData | DataLoader, val: SplitData | DataLoader) -> dict[str, Any]:
        if not (isinstance(train, SplitData) and isinstance(val, SplitData)):
            return {}
        return {"n_train": len(train), "n_val": len(val), "in_base": train.in_base, "in_exp": train.in_exp,
                "exp_columns": train.exp_columns, "positive_rate_train": train.positive_rate,
                "positive_rate_val": val.positive_rate}


# --------------------------------------------------------------------------------------
# Atalhos de alto nível (para P4/P5)
# --------------------------------------------------------------------------------------
def train_model(experiment: str, train: SplitData, val: SplitData, seed: int,
                train_config: Optional[TrainConfig] = None, model_kwargs: Optional[dict[str, Any]] = None,
                output_dir: Path | str = config.RESULTS, tag: Optional[str] = None,
                model: Optional[nn.Module] = None, extra_metadata: Optional[dict[str, Any]] = None) -> TrainResult:
    """Fixa a seed, constrói o modelo registrado (ou usa ``model``) e treina com early stopping.

    ``model`` permite treinar um modelo não registrado; nesse caso construa-o depois de ``set_seed(seed)``.
    """
    train_config = train_config or TrainConfig()
    set_seed(seed, train_config.deterministic)
    if model is None:
        model = build_model(experiment, in_base=train.in_base, in_exp=train.in_exp, **(model_kwargs or {}))
    trainer = Trainer(model, experiment, seed, train_config, output_dir, tag, extra_metadata)
    return trainer.fit(train, val)


def train_model_fixed(experiment: str, train: SplitData, seed: int,
                      train_config: Optional[TrainConfig] = None, model_kwargs: Optional[dict[str, Any]] = None,
                      output_dir: Path | str = config.RESULTS, tag: Optional[str] = None,
                      model: Optional[nn.Module] = None, extra_metadata: Optional[dict[str, Any]] = None) -> TrainResult:
    """Fixa a seed antes de construir o modelo e treina por ``train_config.max_epochs`` épocas."""
    _check_not_test(train, "treino")
    train_config = train_config or TrainConfig()
    set_seed(seed, train_config.deterministic)
    if model is None:
        model = build_model(experiment, in_base=train.in_base, in_exp=train.in_exp, **(model_kwargs or {}))
    trainer = Trainer(model, experiment, seed, train_config, output_dir, tag, extra_metadata)
    return trainer.fit_fixed_epochs(train)


def load_checkpoint(path: Path | str, model: Optional[nn.Module] = None,
                    map_location: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Carrega o checkpoint. Sem ``model``, reconstrói pelo registro (``experiment`` + ``model_hparams``)."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if model is None:
        hparams = dict(checkpoint.get("model_hparams") or {})
        if not hparams:
            raise ValueError("Checkpoint sem model_hparams: passe o `model` já instanciado.")
        in_base, in_exp = hparams.pop("in_base"), hparams.pop("in_exp")
        model = build_model(checkpoint["experiment"], in_base=in_base, in_exp=in_exp, **hparams)
    state = checkpoint["model_state_dict"]
    from src.models.fusion import MLPIntermediateFusion, MLPLateAdditiveFusion

    legacy_names = {}
    if isinstance(model, MLPIntermediateFusion):
        legacy_names = {"first": "first_hidden", "second": "second_hidden"}
    elif isinstance(model, MLPLateAdditiveFusion):
        legacy_names = {"base": "base_branch", "experimental": "price_branch"}
    if legacy_names:
        state = state.copy()
        for key in list(state):
            prefix, _, suffix = key.partition(".")
            if prefix in legacy_names:
                canonical = f"{legacy_names[prefix]}.{suffix}"
                if canonical in state:
                    raise ValueError(f"Checkpoint com chaves duplicadas para {canonical}.")
                state[canonical] = state.pop(key)
    model.load_state_dict(state)
    model.to(map_location).eval()
    return model, checkpoint


def predict_split(model: nn.Module, split: SplitData, experiment: str, seed: int,
                  batch_size: int = 1024) -> pd.DataFrame:
    """Previsões no formato padronizado: ``product_id, y_true, y_prob, experiment, seed, split``."""
    df = pd.DataFrame({
        "product_id": split.product_id,
        "y_true": split.y.astype(int),
        "y_prob": predict_proba(model, split, batch_size),
        "experiment": experiment,
        "seed": seed,
        "split": split.name,
    })
    return df[config.PREDICTION_COLUMNS]


def predict_from_checkpoint(checkpoint_path: Path | str, splits: Sequence[SplitData],
                            model: Optional[nn.Module] = None) -> pd.DataFrame:
    """Carrega o melhor checkpoint e gera previsões padronizadas para várias partições."""
    model, ckpt = load_checkpoint(checkpoint_path, model)
    return pd.concat([predict_split(model, s, ckpt["experiment"], ckpt["seed"]) for s in splits],
                     ignore_index=True)


def save_predictions(predictions: pd.DataFrame, path: Path | str) -> Path:
    if list(predictions.columns) != config.PREDICTION_COLUMNS:
        raise ValueError(f"Colunas fora do padrão: {list(predictions.columns)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False)
    return path
