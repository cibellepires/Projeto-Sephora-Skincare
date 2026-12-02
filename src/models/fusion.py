"""E3 (Intermediate Fusion: preço concatenado após Dense 64) e E4 (Late Additive Fusion: soma de logits).

Responsável: P4 — Gustavo Pires
"""

from collections.abc import Sequence

import torch
from torch import nn

from src import config
from src.models.mlp import (BaseFusionMLP, DEFAULT_HIDDEN_SIZES, MLPEarlyFusion, MLPWithoutFeature, dense_block,
                            mlp_trunk, register_model)


@register_model("E3")
class MLPIntermediateFusion(BaseFusionMLP):
    """Concatena a feature experimental após o primeiro bloco oculto."""

    def __init__(self, in_base: int, in_exp: int = 1, hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
                 activation: str = "relu", dropout: float = config.DROPOUT) -> None:
        super().__init__(in_base, in_exp, hidden_sizes=list(hidden_sizes), activation=activation, dropout=dropout)
        first_width, second_width = hidden_sizes
        self.first = dense_block(in_base, first_width, activation, dropout)
        self.second = dense_block(first_width + in_exp, second_width, activation, dropout)
        self.head = nn.Linear(second_width, 1)

    def forward(self, x_base: torch.Tensor, x_exp: torch.Tensor | None = None) -> torch.Tensor:
        combined = torch.cat((self.first(x_base), self._require_exp(x_exp)), dim=-1)
        return self.head(self.second(combined)).squeeze(-1)


@register_model("E4")
class MLPLateAdditiveFusion(BaseFusionMLP):
    """Soma os logits dos caminhos independentes de x_base e x_exp."""

    def __init__(self, in_base: int, in_exp: int = 1, hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
                 activation: str = "relu", dropout: float = config.DROPOUT, exp_hidden_size: int = 16) -> None:
        super().__init__(in_base, in_exp, hidden_sizes=list(hidden_sizes), activation=activation,
                         dropout=dropout, exp_hidden_size=exp_hidden_size)
        self.base = nn.Sequential(mlp_trunk(in_base, hidden_sizes, activation, dropout),
                                  nn.Linear(hidden_sizes[-1], 1))
        self.experimental = nn.Sequential(dense_block(in_exp, exp_hidden_size, activation, dropout),
                                          nn.Linear(exp_hidden_size, 1))

    def forward(self, x_base: torch.Tensor, x_exp: torch.Tensor | None = None) -> torch.Tensor:
        return (self.base(x_base) + self.experimental(self._require_exp(x_exp))).squeeze(-1)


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


@register_model("E4m_cap")
class MLPLateAdditiveBrandFusionMatched(MLPLateAdditiveFusion):
    """Marca em ramo aditivo com largura ajustada por fold."""
