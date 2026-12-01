# P3 — MLP base, E1/E2 e engine de treino

**Responsável:** Felipe Rodrigues (P3)
**Código:** [`src/models/mlp.py`](../src/models/mlp.py) · [`src/training/`](../src/training/) · [`scripts/run_e1_e2.py`](../scripts/run_e1_e2.py) · testes em [`tests/`](../tests/)

---

## 1. O contrato que todos os modelos seguem

```python
forward(self, x_base: Tensor[N, in_base], x_exp: Tensor[N, in_exp] | None = None) -> Tensor[N]   # logits
```

- `x_base`: demais features. `x_exp`: feature experimental (hoje só o preço, `in_exp = 1`).
- A saída é **1 logit bruto por exemplo**, com shape `(N,)` e **sem sigmoid**, porque a perda é `BCEWithLogitsLoss`.
- O `Dataset` devolve `(x_base, x_exp, y)` para todos os experimentos. Cada modelo escolhe o que fazer com `x_exp`.

| ID | Classe | O que faz com `x_exp` | Parâmetros (in_base = d) |
|---|---|---|---|
| E1 | `MLPWithoutFeature` | ignora | `64d + 2.177` |
| E2 | `MLPEarlyFusion` | concatena na entrada | E1 + `64·in_exp` |

`2.177 = 64 (bias) + 64·32 + 32 + 32 + 1`. Dropout é aplicado após cada ReLU oculta quando `dropout > 0` (padrão `0.0`, `config.DROPOUT`).

**Dados:** E1 e E2 (e E3/E4) leem **o mesmo arquivo `*_com_preco_*`** de P1. `x_base` são todas as colunas exceto `product_id, family_id, y, fold` e a feature experimental. Assim, todas as arquiteturas recebem as mesmas demais features (regra de integração 3).

---

## 2. Para a P4 — implementar E3 e E4

Em [`src/models/fusion.py`](../src/models/fusion.py), herde de `BaseFusionMLP` e registre o experimento:

```python
import torch
from torch import nn
from src.models.mlp import BaseFusionMLP, DEFAULT_HIDDEN_SIZES, dense_block, register_model


@register_model("E3")
class MLPIntermediateFusion(BaseFusionMLP):
    def __init__(self, in_base, in_exp=1, hidden_sizes=DEFAULT_HIDDEN_SIZES, activation="relu", dropout=0.0):
        # os kwargs passados ao super() ficam no checkpoint e permitem recarregar o modelo
        super().__init__(in_base, in_exp, hidden_sizes=list(hidden_sizes), activation=activation, dropout=dropout)
        h1, h2 = hidden_sizes
        self.block1 = dense_block(in_base, h1, activation, dropout)          # demais → 64
        self.block2 = dense_block(h1 + in_exp, h2, activation, dropout)      # concat(64, preço) → 32
        self.head = nn.Linear(h2, 1)

    def forward(self, x_base, x_exp=None):
        h = torch.cat([self.block1(x_base), self._require_exp(x_exp)], dim=-1)
        return self.head(self.block2(h)).squeeze(-1)                         # (N,)
```

Para E4, a ideia é a mesma: `logit = mlp(x_base) + g(x_exp)`. Use `mlp_trunk(in_base)` com `nn.Linear(32, 1)` para o caminho principal e uma rede pequena para `g`.

Regras:
- Use `self._require_exp(x_exp)`: ela valida o shape e aceita `(N,)` para uma única feature.
- Retorne `(N,)` com `.squeeze(-1)`, sem sigmoid.
- `build_model("E3", ...)` importa `src.models.fusion` automaticamente, então o registro funciona sem mudar o executor.
- Contagem de parâmetros: `model.num_trainable_params()` ou `count_trainable_parameters(model)`.
- Não é preciso escrever loop de treino: `train_model("E3", ...)` já funciona.

---

## 3. Para a P5 — executor com múltiplas seeds

```python
from src import config
from src.training import TrainConfig, load_p1_fold, load_csv_splits, train_model, predict_split, save_predictions

splits = load_csv_splits(train_csv, val_csv, test_csv)   # ou load_p1_fold(k) para um fold de desenvolvimento
cfg = TrainConfig()                                       # lr=1e-3, AdamW, batch 32, paciência 15, máx. 150

for experiment in ["E1", "E2", "E3", "E4"]:
    for seed in config.SEEDS:
        res = train_model(experiment, splits["train"], splits["val"], seed, cfg,
                          model_kwargs={"dropout": 0.0}, output_dir=config.RESULTS)
        # o modelo devolvido já tem os pesos do melhor checkpoint (menor val_loss)
        preds = pd.concat([predict_split(res.model, splits[s], experiment, seed) for s in ("val", "test")])
        save_predictions(preds, config.PREDICTIONS / f"{res.metadata['run']}_predictions.csv")
        res.metadata  # num_trainable_params, best_epoch, epochs_trained, training_time_seconds, ...
```

- `train_model` chama `set_seed(seed)` **antes** de construir o modelo. Mesma seed significa mesmos pesos iniciais, mesma ordem de batches e mesmas losses (testado).
- Para um modelo que não está no registro, passe `model=...`, construído depois de `set_seed(seed)`.
- `tag="fold03"` muda o nome da execução para `E2_fold03_seed42` e evita sobrescrever arquivos ao rodar vários folds.
- Para recarregar depois: `predict_from_checkpoint(path, [splits["test"]])` ou `load_checkpoint(path)`.

**O teste nunca entra no treino:** `Trainer.fit` levanta erro se receber uma partição com `name == "test"`. O teste só aparece em `predict_split`, depois que o checkpoint já foi escolhido pela validação.

---

## 4. O que é salvo

Com `run = {experimento}[_{tag}]_seed{seed}`, dentro de `output_dir` (padrão `results/`):

| Arquivo | Conteúdo |
|---|---|
| `checkpoints/{run}/best_model.pt` | `model_state_dict`, `optimizer_state_dict`, `epoch`, `val_loss`, `config` (hiperparâmetros de treino + do modelo), `seed`, `experiment`, `model_hparams` |
| `histories/{run}_history.csv` / `.json` | `epoch, train_loss, val_loss, generalization_gap, train_loss_running, is_best, epoch_time_seconds` |
| `histories/{run}_metadata.json` | `num_trainable_params, best_epoch, best_val_loss, train_loss_at_best_epoch, epochs_trained, stopped_early, training_time_seconds, seed, experiment_name, hyperparameters`, tamanhos e taxa de positivos |
| `predictions/{run}_predictions.csv` (pelo script) | `product_id, y_true, y_prob, experiment, seed, split` |

Sobre as losses:
- `train_loss` é a Log Loss do treino **em modo eval** (sem dropout), calculada no fim de cada época. Assim ela é comparável à `val_loss`, e `generalization_gap = val_loss − train_loss` segue a definição do README.
- `train_loss_running` é a média das perdas dos minibatches durante a época, em modo train.
- A melhora no early stopping é estrita (`val_loss < melhor − min_delta`, com `min_delta = 0`). O treino para após 15 épocas seguidas sem melhora.
- `weight_decay` padrão é `0.01`, o padrão do AdamW no PyTorch. O README não fixa esse valor.

---

## 5. Linha de comando

```bash
# validação do pipeline sem os dados reais
python scripts/run_e1_e2.py --synthetic --experiment both --seed 42 123 2024

# fold de desenvolvimento de P1 (data/processed/validacao_cruzada/fold_03/treino_com_preco_padronizado.csv ...)
python scripts/run_e1_e2.py --fold 3 --experiment both --seed 42 123 2024

# partição final (caminhos explícitos de P1)
python scripts/run_e1_e2.py --train-csv <treino>.csv --val-csv <val>.csv --test-csv <teste>.csv

# outras opções: --dropout 0.2 --epochs 150 --patience 15 --lr 1e-3 --weight-decay 0.01 --batch-size 32
#                --activation relu --output-dir results --exp-feature numericas__preco_por_unidade --verbose
```

Testes: `python -m pytest tests -q`.

---

## 6. Pendências que dependem da P1

- O nome dos arquivos da **partição final** (treino/validação/teste reservado) ainda não está definido no repositório. Por enquanto, use `--train-csv/--val-csv/--test-csv`. Quando a P1 fixar os nomes, basta um atalho como `load_p1_fold`.
- O adaptador segue as colunas da P1 usadas pela P2. Se os arquivos `sem_preco` e `com_preco` diferirem em algo além da coluna de preço, vale avisar, porque E1 usa o arquivo `com_preco` sem a coluna de preço.
