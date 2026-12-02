"""Arquiteturas E3 (Intermediate Fusion) e E4 (Late Additive Fusion).

Responsável: P4 — Júlia Biancolini
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from src import config
from src.models.mlp import BaseFusionMLP, DEFAULT_HIDDEN_SIZES, MLPEarlyFusion, MLPWithoutFeature, dense_block, mlp_trunk, register_model


@register_model("E3")
class MLPIntermediateFusion(BaseFusionMLP):
    """Concatena o preço à representação da primeira camada oculta."""

    def __init__(
        self,
        in_base: int,
        in_exp: int = 1,
        hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
        activation: str = "relu",
        dropout: float = config.DROPOUT,
    ) -> None:
        super().__init__(in_base, in_exp, hidden_sizes=list(hidden_sizes), activation=activation, dropout=dropout)
        first_width, second_width = hidden_sizes
        self.first_hidden = dense_block(in_base, first_width, activation, dropout)
        self.second_hidden = dense_block(first_width + in_exp, second_width, activation, dropout)
        self.head = nn.Linear(second_width, 1)

    def forward(self, x_base: torch.Tensor, x_exp: torch.Tensor | None = None) -> torch.Tensor:
        price = self._require_exp(x_exp)
        base_features = self.first_hidden(x_base)
        combined_features = torch.cat((base_features, price), dim=-1)
        return self.head(self.second_hidden(combined_features)).squeeze(-1)


@register_model("E4")
class MLPLateAdditiveFusion(BaseFusionMLP):
    """Soma os logits de dois ramos independentes para demais features e preço."""

    default_exp_width = 10

    def __init__(
        self,
        in_base: int,
        in_exp: int = 1,
        hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
        activation: str = "relu",
        dropout: float = config.DROPOUT,
        price_hidden_size: int | None = None,
        *,
        exp_hidden_size: int | None = None,
    ) -> None:
        if price_hidden_size is not None and exp_hidden_size is not None:
            raise ValueError("Informe apenas um argumento para a largura experimental.")
        width = exp_hidden_size if exp_hidden_size is not None else price_hidden_size
        width = self.default_exp_width if width is None else width
        if width <= 0:
            raise ValueError("A largura experimental deve ser > 0.")
        use_exp_key = exp_hidden_size is not None or (price_hidden_size is None and self.default_exp_width != 10)
        width_key = "exp_hidden_size" if use_exp_key else "price_hidden_size"
        super().__init__(in_base, in_exp, hidden_sizes=list(hidden_sizes), activation=activation, dropout=dropout,
                         **{width_key: width})

        self.base_branch = nn.Sequential(
            mlp_trunk(in_base, hidden_sizes, activation, dropout),
            nn.Linear(hidden_sizes[-1], 1),
        )
        self.price_branch = nn.Sequential(
            dense_block(in_exp, width, activation, dropout),
            nn.Linear(width, 1),
        )

    def forward(self, x_base: torch.Tensor, x_exp: torch.Tensor | None = None) -> torch.Tensor:
        price = self._require_exp(x_exp)
        if price.shape != (x_base.shape[0], self.in_exp):
            raise ValueError("x_exp deve ter shape (N, in_exp), com o mesmo N de x_base.")
        return (self.base_branch(x_base) + self.price_branch(price)).squeeze(-1)


@register_model("E4-10")
class MLPLateAdditivePrice10(MLPLateAdditiveFusion):
    """Variante principal do preço, com dez unidades."""


@register_model("E4-16")
class MLPLateAdditivePrice16(MLPLateAdditiveFusion):
    """Variante de sensibilidade do preço, com dezesseis unidades."""

    default_exp_width = 16


@register_model("E1m")
class MLPWithoutBrand(MLPWithoutFeature):
    """Controle sem acesso às colunas de marca."""


@register_model("E2m")
class MLPEarlyBrandFusion(MLPEarlyFusion):
    """Marca concatenada às entradas."""


@register_model("E3m")
class MLPIntermediateBrandFusion(MLPIntermediateFusion):
    """Marca concatenada à saída do primeiro bloco."""


@register_model("E4m")
class MLPLateAdditiveBrandFusion(MLPLateAdditiveFusion):
    """Marca em ramo aditivo com a largura de referência."""

    default_exp_width = 16


@register_model("E4m_cap")
class MLPLateAdditiveBrandFusionMatched(MLPLateAdditiveBrandFusion):
    """Marca em ramo aditivo com largura ajustada por fold."""
