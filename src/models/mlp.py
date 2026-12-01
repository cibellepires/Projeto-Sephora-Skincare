"""MLP base 64 -> 32 -> 1. E1 (sem preço) e E2 (Early Fusion: preço concatenado na entrada).

Responsável: P3 — Felipe Rodrigues

Contrato comum a TODOS os modelos (E1–E4)
-----------------------------------------
    forward(x_base: Tensor[N, in_base], x_exp: Tensor[N, in_exp] | None = None) -> Tensor[N]

* ``x_base``: demais features (todas as colunas de entrada exceto a feature experimental).
* ``x_exp``: feature(s) experimental(is) — inicialmente só o preço (``in_exp = 1``).
* Saída: **1 logit bruto por exemplo**, shape ``(N,)``. Sem sigmoid: a perda é
  ``BCEWithLogitsLoss`` e a probabilidade é ``torch.sigmoid(logit)`` na inferência.

Assim o mesmo ``Dataset``/``DataLoader``/``Trainer`` serve para E1 (ignora ``x_exp``), E2 (concatena na
entrada), E3 (concatena após a 1ª camada oculta) e E4 (caminho aditivo separado). Novos modelos devem
herdar de :class:`BaseFusionMLP` e, opcionalmente, ser registrados com :func:`register_model`.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import torch
from torch import nn

from src import config

DEFAULT_HIDDEN_SIZES: tuple[int, int] = (config.HIDDEN_1, config.HIDDEN_2)

ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "elu": nn.ELU,
    "leaky_relu": nn.LeakyReLU,
}


# --------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------
def count_trainable_parameters(model: nn.Module) -> int:
    """Número de parâmetros treináveis (``requires_grad=True``) do modelo."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_activation(name: str) -> nn.Module:
    """Instancia a ativação pelo nome (``relu``, ``gelu``, ``tanh``, ``elu``, ``leaky_relu``)."""
    try:
        return ACTIVATIONS[name.lower()]()
    except KeyError as exc:
        raise ValueError(f"Ativação desconhecida: {name!r}. Opções: {sorted(ACTIVATIONS)}") from exc


def dense_block(in_features: int, out_features: int, activation: str = "relu",
                dropout: float = config.DROPOUT) -> nn.Sequential:
    """``Linear -> ativação -> [Dropout]`` (dropout só é adicionado quando ``dropout > 0``)."""
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout deve estar em [0, 1); recebido {dropout}")
    layers: list[nn.Module] = [nn.Linear(in_features, out_features), make_activation(activation)]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def mlp_trunk(in_features: int, hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
              activation: str = "relu", dropout: float = config.DROPOUT) -> nn.Sequential:
    """Pilha de ``dense_block`` (ex.: in -> 64 -> 32). Não inclui a camada de saída."""
    blocks: list[nn.Module] = []
    prev = in_features
    for width in hidden_sizes:
        blocks.append(dense_block(prev, width, activation, dropout))
        prev = width
    return nn.Sequential(*blocks)


# --------------------------------------------------------------------------------------
# Classe base (contrato) e registro de experimentos
# --------------------------------------------------------------------------------------
class BaseFusionMLP(nn.Module):
    """Classe base de todos os modelos do projeto.

    Subclasses devem:
      * chamar ``super().__init__(in_base, in_exp, **hparams)`` (os ``hparams`` ficam salvos no checkpoint
        e permitem reconstruir o modelo com :func:`build_model`);
      * implementar ``forward(x_base, x_exp=None)`` retornando logits de shape ``(N,)``;
      * definir ``uses_exp = False`` se a feature experimental for ignorada (como em E1).
    """

    experiment: str = ""
    uses_exp: bool = True

    def __init__(self, in_base: int, in_exp: int = 1, **hparams: Any) -> None:
        super().__init__()
        if in_base <= 0:
            raise ValueError(f"in_base deve ser > 0; recebido {in_base}")
        if self.uses_exp and in_exp <= 0:
            raise ValueError(f"{type(self).__name__} usa a feature experimental: in_exp deve ser > 0")
        self.in_base = in_base
        self.in_exp = in_exp
        self.hparams: dict[str, Any] = {"in_base": in_base, "in_exp": in_exp, **hparams}

    def forward(self, x_base: torch.Tensor, x_exp: Optional[torch.Tensor] = None) -> torch.Tensor:
        raise NotImplementedError

    def _require_exp(self, x_exp: Optional[torch.Tensor]) -> torch.Tensor:
        if x_exp is None:
            raise ValueError(f"{type(self).__name__} ({self.experiment}) precisa de x_exp, mas recebeu None.")
        if x_exp.dim() == 1:  # aceita (N,) para uma única feature experimental
            x_exp = x_exp.unsqueeze(-1)
        if x_exp.shape[-1] != self.in_exp:
            raise ValueError(f"x_exp com {x_exp.shape[-1]} colunas; esperado in_exp={self.in_exp}.")
        return x_exp

    def num_trainable_params(self) -> int:
        return count_trainable_parameters(self)


MODEL_REGISTRY: dict[str, type[BaseFusionMLP]] = {}


def register_model(experiment: str) -> Callable[[type[BaseFusionMLP]], type[BaseFusionMLP]]:
    """Decorador que registra um modelo sob um ID de experimento (``"E1"``, ``"E3"``...)."""
    def decorator(cls: type[BaseFusionMLP]) -> type[BaseFusionMLP]:
        key = experiment.upper()
        if key in MODEL_REGISTRY and MODEL_REGISTRY[key] is not cls:
            raise ValueError(f"Experimento {key} já registrado para {MODEL_REGISTRY[key].__name__}.")
        cls.experiment = key
        MODEL_REGISTRY[key] = cls
        return cls
    return decorator


def available_experiments() -> list[str]:
    _import_optional_models()
    return sorted(MODEL_REGISTRY)


def build_model(experiment: str, in_base: int, in_exp: int = 1, **kwargs: Any) -> BaseFusionMLP:
    """Constrói o modelo registrado para ``experiment`` (E1, E2 e, quando P4 registrar, E3/E4)."""
    _import_optional_models()
    key = experiment.upper()
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Experimento {experiment!r} não registrado. Disponíveis: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key](in_base=in_base, in_exp=in_exp, **kwargs)


def _import_optional_models() -> None:
    """Importa ``src.models.fusion`` (P4) para que E3/E4 se registrem, se existirem."""
    try:
        import src.models.fusion  # noqa: F401
    except ImportError:
        pass


# --------------------------------------------------------------------------------------
# E1 e E2
# --------------------------------------------------------------------------------------
@register_model("E1")
class MLPWithoutFeature(BaseFusionMLP):
    """E1 — MLP sem a feature experimental.

    ``x_base -> Linear(in_base, 64) -> ReLU -> [Dropout] -> Linear(64, 32) -> ReLU -> [Dropout] -> Linear(32, 1)``

    ``x_exp`` é aceito (assinatura unificada) e **ignorado**.
    """

    uses_exp = False

    def __init__(self, in_base: int, in_exp: int = 1, hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
                 activation: str = "relu", dropout: float = config.DROPOUT) -> None:
        super().__init__(in_base, in_exp, hidden_sizes=list(hidden_sizes), activation=activation,
                         dropout=dropout)
        self.trunk = mlp_trunk(in_base, hidden_sizes, activation, dropout)
        self.head = nn.Linear(hidden_sizes[-1], 1)

    def forward(self, x_base: torch.Tensor, x_exp: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.head(self.trunk(x_base)).squeeze(-1)


@register_model("E2")
class MLPEarlyFusion(BaseFusionMLP):
    """E2 — Early Fusion: feature experimental concatenada na entrada.

    ``concat(x_base, x_exp) -> Linear(in_base + in_exp, 64) -> ReLU -> [Dropout] -> Linear(64, 32) -> ReLU
    -> [Dropout] -> Linear(32, 1)``

    Tem exatamente ``64 * in_exp`` parâmetros a mais que E1 (pesos extras da 1ª camada).
    """

    def __init__(self, in_base: int, in_exp: int = 1, hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
                 activation: str = "relu", dropout: float = config.DROPOUT) -> None:
        super().__init__(in_base, in_exp, hidden_sizes=list(hidden_sizes), activation=activation,
                         dropout=dropout)
        self.trunk = mlp_trunk(in_base + in_exp, hidden_sizes, activation, dropout)
        self.head = nn.Linear(hidden_sizes[-1], 1)

    def forward(self, x_base: torch.Tensor, x_exp: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = torch.cat([x_base, self._require_exp(x_exp)], dim=-1)
        return self.head(self.trunk(x)).squeeze(-1)
