"""Testes das arquiteturas E1/E2 e do contrato forward(x_base, x_exp)."""
import pytest
import torch
from torch import nn

from src.models.mlp import (BaseFusionMLP, MLPEarlyFusion, MLPWithoutFeature, build_model,
                            count_trainable_parameters, register_model)

IN_BASE, N = 12, 8


def _inputs(in_exp: int = 1, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(N, IN_BASE, generator=g), torch.randn(N, in_exp, generator=g)


@pytest.mark.parametrize("cls", [MLPWithoutFeature, MLPEarlyFusion])
@pytest.mark.parametrize("in_exp", [1, 3])
def test_output_shape_is_one_logit_per_example(cls, in_exp):
    model = cls(IN_BASE, in_exp)
    xb, xe = _inputs(in_exp)
    out = model(xb, xe)
    assert out.shape == (N,)
    assert out.dtype == torch.float32


def test_architecture_64_32_1_without_sigmoid():
    model = MLPEarlyFusion(IN_BASE, 1)
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == [(IN_BASE + 1, 64), (64, 32), (32, 1)]
    assert not any(isinstance(m, nn.Sigmoid) for m in model.modules())
    assert all(isinstance(m, nn.ReLU) for m in model.modules() if isinstance(m, (nn.ReLU, nn.GELU, nn.Tanh)))


def test_e1_ignores_x_exp():
    torch.manual_seed(0)
    model = MLPWithoutFeature(IN_BASE, 1).eval()
    xb, xe = _inputs()
    out = model(xb, xe)
    assert torch.equal(out, model(xb, xe * 100 + 7))
    assert torch.equal(out, model(xb, None))
    assert torch.equal(out, model(xb))


def test_e2_uses_x_exp_and_requires_it():
    torch.manual_seed(0)
    model = MLPEarlyFusion(IN_BASE, 1).eval()
    xb, xe = _inputs()
    assert not torch.allclose(model(xb, xe), model(xb, xe + 1.0))
    assert torch.equal(model(xb, xe), model(xb, xe.squeeze(-1)))  # aceita (N,) para 1 feature
    with pytest.raises(ValueError):
        model(xb, None)
    with pytest.raises(ValueError):
        model(xb, torch.randn(N, 2))


@pytest.mark.parametrize("in_exp", [1, 3])
def test_e2_has_exactly_64_times_in_exp_more_params(in_exp):
    e1, e2 = MLPWithoutFeature(IN_BASE, in_exp), MLPEarlyFusion(IN_BASE, in_exp)
    assert count_trainable_parameters(e2) - count_trainable_parameters(e1) == 64 * in_exp
    first_e1, first_e2 = e1.trunk[0][0], e2.trunk[0][0]
    assert first_e2.weight.numel() - first_e1.weight.numel() == 64 * in_exp


def test_parameter_count_formula():
    expected = (IN_BASE * 64 + 64) + (64 * 32 + 32) + (32 + 1)
    assert MLPWithoutFeature(IN_BASE).num_trainable_params() == expected
    frozen = MLPWithoutFeature(IN_BASE)
    for p in frozen.head.parameters():
        p.requires_grad = False
    assert count_trainable_parameters(frozen) == expected - 33


def test_dropout_only_when_positive():
    assert not any(isinstance(m, nn.Dropout) for m in MLPWithoutFeature(IN_BASE, dropout=0.0).modules())
    drops = [m for m in MLPEarlyFusion(IN_BASE, dropout=0.3).modules() if isinstance(m, nn.Dropout)]
    assert len(drops) == 2 and all(d.p == 0.3 for d in drops)
    with pytest.raises(ValueError):
        MLPWithoutFeature(IN_BASE, dropout=1.0)


def test_configurable_activation():
    model = MLPWithoutFeature(IN_BASE, activation="gelu")
    assert sum(isinstance(m, nn.GELU) for m in model.modules()) == 2
    with pytest.raises(ValueError):
        MLPWithoutFeature(IN_BASE, activation="nope")


def test_registry_builds_e1_e2_and_rejects_unknown():
    assert isinstance(build_model("E1", IN_BASE, 1), MLPWithoutFeature)
    assert isinstance(build_model("e2", IN_BASE, 1, dropout=0.1), MLPEarlyFusion)
    with pytest.raises(KeyError):
        build_model("E99", IN_BASE, 1)


def test_same_seed_same_initial_weights():
    torch.manual_seed(7)
    a = MLPEarlyFusion(IN_BASE)
    torch.manual_seed(7)
    b = MLPEarlyFusion(IN_BASE)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb)


def test_subclass_contract_for_p4():
    """Um modelo no estilo E3 herdando de BaseFusionMLP funciona com o registro."""

    @register_model("E_TEST_MID")
    class Mid(BaseFusionMLP):
        def __init__(self, in_base, in_exp=1, dropout=0.0):
            super().__init__(in_base, in_exp, dropout=dropout)
            self.l1 = nn.Sequential(nn.Linear(in_base, 64), nn.ReLU())
            self.l2 = nn.Sequential(nn.Linear(64 + in_exp, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x_base, x_exp=None):
            return self.l2(torch.cat([self.l1(x_base), self._require_exp(x_exp)], -1)).squeeze(-1)

    model = build_model("E_TEST_MID", IN_BASE, 1)
    xb, xe = _inputs()
    assert model(xb, xe).shape == (N,)
    assert model.hparams == {"in_base": IN_BASE, "in_exp": 1, "dropout": 0.0}
