"""Adaptador entre os arquivos de P1 e o contrato ``(x_base, x_exp, y)`` dos modelos.

Responsável: P3 — Felipe Rodrigues

Formato de entrada (contrato de P1, ver ``src/config.py``)
----------------------------------------------------------
CSV com colunas ``product_id, family_id, y, fold`` (não são features) + colunas de features já
transformadas (padronizadas/one-hot, ajustadas só no treino). A feature experimental é
``config.EXPERIMENTAL_FEATURE`` (``numericas__preco_por_unidade``).

E1 e E2 leem **o mesmo arquivo ``*_com_preco_*``**: ``x_base`` = todas as features exceto a experimental,
``x_exp`` = a experimental. Isso garante que todas as arquiteturas recebam exatamente as mesmas demais
features (regra de integração 3) e que a única diferença seja a forma de usar ``x_exp``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src import config

SPLIT_NAMES = ("train", "val", "test")


@dataclass
class SplitData:
    """Uma partição pronta para o modelo. Arrays em float32; ``y`` em {0, 1}."""

    name: str
    x_base: np.ndarray
    x_exp: np.ndarray
    y: np.ndarray
    product_id: np.ndarray
    base_columns: list[str] = field(default_factory=list)
    exp_columns: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.name not in SPLIT_NAMES:
            raise ValueError(f"name deve ser um de {SPLIT_NAMES}; recebido {self.name!r}")
        self.x_base = np.ascontiguousarray(self.x_base, dtype=np.float32)
        self.x_exp = np.ascontiguousarray(self.x_exp, dtype=np.float32).reshape(len(self.x_base), -1)
        self.y = np.asarray(self.y, dtype=np.float32).reshape(-1)
        self.product_id = np.asarray(self.product_id)
        n = len(self.x_base)
        if not (len(self.x_exp) == len(self.y) == len(self.product_id) == n):
            raise ValueError(f"Tamanhos inconsistentes na partição {self.name}.")
        if not np.isin(self.y, (0.0, 1.0)).all():
            raise ValueError(f"Alvo da partição {self.name} contém valores fora de {{0, 1}}.")
        for arr, what in ((self.x_base, "x_base"), (self.x_exp, "x_exp")):
            if not np.isfinite(arr).all():
                raise ValueError(f"{what} da partição {self.name} contém NaN/inf.")

    def __len__(self) -> int:
        return len(self.y)

    @property
    def in_base(self) -> int:
        return self.x_base.shape[1]

    @property
    def in_exp(self) -> int:
        return self.x_exp.shape[1]

    @property
    def positive_rate(self) -> float:
        return float(self.y.mean()) if len(self) else float("nan")


class FusionDataset(Dataset):
    """``Dataset`` que devolve ``(x_base, x_exp, y)`` — igual para E1, E2, E3 e E4."""

    def __init__(self, split: SplitData) -> None:
        # torch.tensor copia: o Dataset não compartilha memória com os arrays (às vezes somente leitura) de P1.
        self.x_base = torch.tensor(split.x_base)
        self.x_exp = torch.tensor(split.x_exp)
        self.y = torch.tensor(split.y)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_base[idx], self.x_exp[idx], self.y[idx]


def make_dataloader(split: SplitData, batch_size: int = config.BATCH_SIZE, shuffle: bool = False,
                    seed: Optional[int] = None, num_workers: int = 0) -> DataLoader:
    """DataLoader determinístico: o embaralhamento usa um ``torch.Generator`` próprio semeado."""
    generator = torch.Generator().manual_seed(seed) if (shuffle and seed is not None) else None
    return DataLoader(FusionDataset(split), batch_size=batch_size, shuffle=shuffle, generator=generator,
                      num_workers=num_workers, drop_last=False)


# --------------------------------------------------------------------------------------
# DataFrame (formato P1) -> SplitData
# --------------------------------------------------------------------------------------
def split_from_frame(df: pd.DataFrame, name: str,
                     exp_columns: Sequence[str] = (config.EXPERIMENTAL_FEATURE,),
                     base_columns: Optional[Sequence[str]] = None,
                     target: str = config.TARGET, id_column: str = "product_id",
                     non_feature_columns: Sequence[str] = tuple(config.NON_FEATURE_COLUMNS)) -> SplitData:
    """Separa ``x_base`` / ``x_exp`` / ``y`` de um DataFrame no formato de P1.

    ``base_columns`` (opcional) fixa a ordem das demais features — use as colunas do treino ao montar
    validação e teste. Se o conjunto de colunas divergir do treino, levanta erro (nunca reordena em silêncio
    colunas diferentes).
    """
    exp_columns = list(exp_columns)
    missing = [c for c in [target, id_column, *exp_columns] if c not in df.columns]
    if missing:
        raise KeyError(f"Colunas ausentes na partição {name}: {missing}")

    excluded = set(non_feature_columns) | set(exp_columns) | {target, id_column}
    found_base = [c for c in df.columns if c not in excluded]
    if base_columns is None:
        base_columns = found_base
    else:
        base_columns = list(base_columns)
        if set(found_base) != set(base_columns):
            extra, absent = sorted(set(found_base) - set(base_columns)), sorted(set(base_columns) - set(found_base))
            raise ValueError(f"Colunas de {name} diferem do treino. Extras: {extra[:5]} Ausentes: {absent[:5]}")

    return SplitData(
        name=name,
        x_base=df[base_columns].to_numpy(dtype=np.float32),
        x_exp=df[exp_columns].to_numpy(dtype=np.float32),
        y=df[target].to_numpy(),
        product_id=df[id_column].to_numpy(),
        base_columns=list(base_columns),
        exp_columns=exp_columns,
    )


def splits_from_frames(frames: dict[str, pd.DataFrame],
                       exp_columns: Sequence[str] = (config.EXPERIMENTAL_FEATURE,)) -> dict[str, SplitData]:
    """Converte ``{"train": df, "val": df, ["test": df]}`` usando as colunas do treino como referência."""
    if "train" not in frames:
        raise KeyError("frames precisa conter 'train'.")
    train = split_from_frame(frames["train"], "train", exp_columns)
    out = {"train": train}
    for name in ("val", "test"):
        if name in frames and frames[name] is not None:
            out[name] = split_from_frame(frames[name], name, exp_columns, base_columns=train.base_columns)
    return out


def read_p1_csv(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def load_csv_splits(train_csv: Path | str, val_csv: Path | str, test_csv: Optional[Path | str] = None,
                    exp_columns: Sequence[str] = (config.EXPERIMENTAL_FEATURE,)) -> dict[str, SplitData]:
    """Carrega partições a partir de caminhos explícitos (ex.: partição final treino/val/teste de P1)."""
    frames = {"train": read_p1_csv(train_csv), "val": read_p1_csv(val_csv)}
    if test_csv is not None:
        frames["test"] = read_p1_csv(test_csv)
    return splits_from_frames(frames, exp_columns)


def p1_fold_paths(fold: int, variant: str = "com_preco", scaling: str = "padronizado") -> dict[str, Path]:
    """Caminhos dos arquivos de um fold de desenvolvimento de P1 (mesma convenção usada pela P2)."""
    folder = config.CV_DIR / f"fold_{fold:02d}"
    return {"train": folder / f"treino_{variant}_{scaling}.csv",
            "val": folder / f"validacao_{variant}_{scaling}.csv"}


def load_p1_fold(fold: int, variant: str = "com_preco", scaling: str = "padronizado",
                 exp_columns: Sequence[str] = (config.EXPERIMENTAL_FEATURE,)) -> dict[str, SplitData]:
    """Treino/validação de um fold de P1. Use a variante ``com_preco`` para E1 **e** E2."""
    paths = p1_fold_paths(fold, variant, scaling)
    return load_csv_splits(paths["train"], paths["val"], exp_columns=exp_columns)
