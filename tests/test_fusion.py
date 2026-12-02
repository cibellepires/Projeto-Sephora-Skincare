"""Testes de roteamento, capacidade e integração com o Trainer para E3 e E4."""
import pytest
import torch
from torch import nn

from src.models import MLPIntermediateFusion, MLPLateAdditiveFusion, available_experiments, build_model
from src.training import TrainConfig, load_checkpoint, predict_proba, train_model


@pytest.mark.parametrize("experiment, model_class", [("E3", MLPIntermediateFusion), ("E4", MLPLateAdditiveFusion)])
def test_fusion_registers_and_returns_one_logit_per_product(experiment, model_class):
    model = build_model(experiment, in_base=4).eval()
    assert experiment in available_experiments()
    assert isinstance(model, model_class)
    assert not any(isinstance(layer, nn.Sigmoid) for layer in model.modules())

    x_base = torch.zeros(1, 4)
    price = torch.ones(1, 1)
    assert model(x_base, price).shape == (1,)
    torch.testing.assert_close(model(x_base, price), model(x_base, price.squeeze(-1)))
    with pytest.raises(ValueError, match="x_exp"):
        model(x_base)
    with pytest.raises(ValueError, match="in_exp"):
        model(x_base, torch.ones(1, 2))


def test_e3_concatenates_price_after_first_hidden_layer():
    model = build_model("E3", in_base=4).eval()
    x_base = torch.randn(3, 4)
    price = torch.tensor([[1.0], [2.0], [3.0]])
    assert model.first_hidden[0].in_features == 4
    assert model.first_hidden[0].out_features == 64
    assert model.second_hidden[0].in_features == 65
    assert model.second_hidden[0].out_features == 32
    combined_features = torch.cat((model.first_hidden(x_base), price), dim=-1)
    expected_logit = model.head(model.second_hidden(combined_features)).squeeze(-1)
    torch.testing.assert_close(model(x_base, price), expected_logit)


def test_e4_price_effect_on_the_logit_is_independent_of_base_features():
    model = build_model("E4", in_base=4).eval()
    for parameter in model.price_branch.parameters():
        nn.init.ones_(parameter)

    x_base = torch.randn(3, 4)
    low_price = torch.ones(3, 1)
    high_price = low_price + 1.0
    price_effect = model(x_base, high_price) - model(x_base, low_price)
    torch.testing.assert_close(price_effect, torch.full((3,), 10.0))
    torch.testing.assert_close(price_effect, model(-x_base, high_price) - model(-x_base, low_price))

    with pytest.raises(ValueError, match="mesmo N"):
        model(x_base, low_price[:1])


@pytest.mark.parametrize("in_exp", [1, 3])
def test_fusion_parameter_counts(in_exp):
    in_base = 12
    base_params = build_model("E1", in_base=in_base, in_exp=in_exp).num_trainable_params()
    e3 = build_model("E3", in_base=in_base, in_exp=in_exp)
    e4 = build_model("E4", in_base=in_base, in_exp=in_exp)
    assert e3.num_trainable_params() == base_params + 32 * in_exp
    assert e4.num_trainable_params() == base_params + 10 * (in_exp + 2) + 1


@pytest.mark.parametrize("experiment, extra_kwargs", [("E3", {}), ("E4", {"price_hidden_size": 7})])
def test_fusion_training_and_checkpoint_roundtrip(splits, tmp_path, experiment, extra_kwargs):
    model_kwargs = {"hidden_sizes": [8, 4], "activation": "tanh", "dropout": 0.1, **extra_kwargs}
    result = train_model(experiment, splits["train"], splits["val"], 42,
                         TrainConfig(max_epochs=2, device="cpu"), model_kwargs, tmp_path)
    restored_model, checkpoint = load_checkpoint(result.checkpoint_path)

    assert checkpoint["experiment"] == experiment
    assert result.metadata["num_trainable_params"] == restored_model.num_trainable_params()
    assert checkpoint["val_loss"] == pytest.approx(result.history["val_loss"].min())
    assert restored_model.hparams == {**model_kwargs, "in_base": splits["train"].in_base,
                                      "in_exp": splits["train"].in_exp}
    torch.testing.assert_close(predict_proba(restored_model, splits["val"]),
                               predict_proba(result.model, splits["val"]))


@pytest.mark.parametrize(("experiment", "kwargs", "legacy_names"), [
    ("E3", {}, {"first_hidden": "first", "second_hidden": "second"}),
    ("E4", {"exp_hidden_size": 16}, {"base_branch": "base", "price_branch": "experimental"}),
    ("E4m_cap", {"exp_hidden_size": 63}, {"base_branch": "base", "price_branch": "experimental"}),
])
def test_p5_checkpoints_with_legacy_layer_names(tmp_path, experiment, kwargs, legacy_names):
    model = build_model(experiment, in_base=4, **kwargs).eval()
    state = {}
    for key, value in model.state_dict().items():
        prefix, _, suffix = key.partition(".")
        state[f"{legacy_names.get(prefix, prefix)}.{suffix}"] = value
    path = tmp_path / "legacy.pt"
    torch.save({"experiment": experiment, "model_hparams": model.hparams, "model_state_dict": state}, path)
    restored, _ = load_checkpoint(path)
    x_base, x_exp = torch.randn(3, 4), torch.randn(3, 1)
    torch.testing.assert_close(restored(x_base, x_exp), model(x_base, x_exp))


def test_price_variants_have_explicit_widths():
    for experiment, width in (("E4-10", 10), ("E4-16", 16), ("E4m", 16)):
        model = build_model(experiment, in_base=4)
        assert model.price_branch[0][0].out_features == width
