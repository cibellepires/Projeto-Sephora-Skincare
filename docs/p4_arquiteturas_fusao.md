# P4 — Intermediate Fusion (E3) e Late Additive Fusion (E4)

**Responsável** — Júlia Biancolini (P4)

**Implementação e testes** — [`src/models/fusion.py`](../src/models/fusion.py) · [`tests/test_fusion.py`](../tests/test_fusion.py)

Os modelos são registrados como `E3` e `E4` e usam o mesmo carregador, a mesma perda e o mesmo treinador de E1/E2. As entradas são `x_base` com shape `(N, d)` e `x_exp` com shape `(N, 1)` no experimento de preço por unidade. O alvo é `y = 1` para `rating ≥ 4,5`. O adaptador separa `numericas__preco_por_unidade` das demais features e exclui `product_id`, `family_id`, `y` e `fold` das entradas. As quatro arquiteturas leem os mesmos arquivos `com_preco_padronizado`, e E1 ignora `x_exp`. [Contrato da P3](p3_mlp_trainer.md) · [Protocolo da P1](../data/processed/LEIA-ME.txt)

## 1. E3 — Intermediate Fusion

```mermaid
flowchart LR
    Base["Demais features · d"] --> Hidden1["Dense 64 + ReLU"]
    Hidden1 --> Concat["Concatenação · 65"]
    Price["Preço · 1"] --> Concat
    Concat --> Hidden2["Dense 32 + ReLU"]
    Hidden2 --> Logit["Dense 1 · logit"]
    Logit --> Prob["Sigmoid na inferência"]
```

Sejam $x$ as demais features, $p$ o preço padronizado e $\phi$ a ReLU na configuração padrão. A representação $h_1 = \phi(W_1x + b_1)$ depende apenas de $x$. A segunda camada calcula $h_2 = \phi(W_2[h_1, p] + b_2)$, e a saída linear é $z_3 = w^\top h_2 + b$. A camada de 32 unidades pode aprender interações entre o preço e a representação de 64 unidades. Em E2, o preço também participa da construção da primeira representação.

## 2. E4 — Late Additive Fusion

```mermaid
flowchart LR
    Base["Demais features · d"] --> Hidden1["Dense 64 + ReLU"]
    Hidden1 --> Hidden2["Dense 32 + ReLU"]
    Hidden2 --> BaseLogit["Dense 1 · logit das demais features"]
    Price["Preço · 1"] --> PriceHidden["Dense 10 + ReLU"]
    PriceHidden --> PriceLogit["Dense 1 · logit do preço"]
    BaseLogit --> Sum["Soma dos logits"]
    PriceLogit --> Sum
    Sum --> Prob["Sigmoid na inferência"]
```

A rede calcula $z_4 = f(x) + g(p)$ e a probabilidade é $\hat{y} = \sigma(z_4)$. Para dois preços, a diferença $z_4(x,p_2) - z_4(x,p_1) = g(p_2) - g(p_1)$ independe de $x$. A diferença na probabilidade pode variar com $x$ devido à sigmoid. O ramo do preço tem dez unidades ocultas para representar uma contribuição não linear com 31 parâmetros adicionais. A comparação entre E2 e E4 abrange tanto o estágio da integração quanto a restrição de aditividade no logit.

## 3. Parâmetros treináveis

Para $d$ features-base, as camadas `d → 64 → 32 → 1` têm $64d + 2177$ parâmetros, contando os vieses. Com um preço escalar, E2 acrescenta 64 pesos na primeira camada e E3 acrescenta 32 na segunda. O ramo `1 → 10 → 1` de E4 acrescenta $10(1+1) + (10+1) = 31$ parâmetros. No treinamento, o valor efetivo é registrado em `num_trainable_params` pelos metadados do `Trainer`.

| Experimento | Fórmula | Sintético (`d = 37`) | Fold 00 (`d = 262`) |
|---|---:|---:|---:|
| E1 — sem preço | `64d + 2177` | 4.545 | 18.945 |
| E2 — Early Fusion | `64d + 2241` | 4.609 | 19.009 |
| E3 — Intermediate Fusion | `64d + 2209` | 4.577 | 18.977 |
| E4 — Late Additive Fusion | `64d + 2208` | 4.576 | 18.976 |

## 4. Reproduzir as execuções

O `forward` devolve logits com shape `(N,)`. O `Trainer` usa `BCEWithLogitsLoss` e mantém o checkpoint com menor Log Loss de validação. As probabilidades são calculadas por `predict_split` com uma aplicação da sigmoid. `price_hidden_size` fica salvo nos hiperparâmetros de E4 com as dimensões, a ativação e o dropout.

As execuções abaixo usam ReLU, dropout zero, AdamW (`lr=0,001`, `weight_decay=0,01`), batch 32 e paciência 15. A execução sintética usa três épocas para verificar o pipeline. A execução real usa o protocolo de até 150 épocas e as três seeds do repositório. O script pode ser executado a partir da raiz do projeto com as dependências de `requirements.txt` instaladas.

```python
import torch

from src import config
from src.training import (
    TrainConfig, load_p1_fold, predict_split, save_predictions, splits_from_frames, train_model,
)
from src.training.synthetic import make_synthetic_frames

torch.set_num_threads(1)
runs = (
    ("synthetic", splits_from_frames(make_synthetic_frames(seed=0)), ("E3", "E4"), (42,), 3),
    ("fold00", load_p1_fold(0), ("E1", "E2", "E3", "E4"), config.SEEDS, config.MAX_EPOCHS),
)

for tag, splits, experiments, seeds, max_epochs in runs:
    training = TrainConfig(device="cpu", max_epochs=max_epochs)
    for experiment in experiments:
        for seed in seeds:
            result = train_model(experiment, splits["train"], splits["val"], seed, training, tag=tag)
            predictions = predict_split(result.model, splits["val"], experiment, seed)
            save_predictions(predictions, config.PREDICTIONS / f"{result.metadata['run']}_predictions.csv")
```

O treinador salva o histórico por época em `results/histories/` e o melhor checkpoint em `results/checkpoints/`. As previsões de validação são salvas em `results/predictions/`, na ordem `product_id`, `y_true`, `y_prob`, `experiment`, `seed`, `split`. O campo `generalization_gap` do histórico contém `val_loss − train_loss`, com ambas as perdas calculadas em modo de avaliação.

```bash
python -m pytest tests -q
```

## 5. Resultados de validação

O relatório de validação cruzada reúne a execução posterior de E1–E4 nos dez folds com três seeds, as referências E0, as curvas e a comparação por bootstrap pareado. As tabelas desta seção registram a verificação inicial do pipeline. [Validação cruzada de P4](../reports/p4_validacao_cruzada.md)

As execuções utilizaram Python 3.12.14, PyTorch 2.15.0+cpu e scikit-learn 1.9.1 em CPU com uma thread do PyTorch. ROC-AUC, Log Loss e Average Precision (AP) usam as probabilidades de validação. F1-macro e Balanced Accuracy usam o limiar `0,5`. O *gap* corresponde à diferença entre as perdas de validação e treino na melhor época.

### Dados sintéticos

O gerador da P3 produziu 800 produtos de treino e 200 de validação, com 51 positivos na validação. E3 e E4 foram treinados com seed `42` por três épocas. Em ambos, o checkpoint da segunda época reproduziu as probabilidades do modelo em memória após recarga pelo registro.

| Experimento | Melhor época / total | ROC-AUC | Log Loss | F1-macro | AP | Balanced Accuracy | Gap | Tempo (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E3 | 2 / 3 | 0,5349 | 0,5644 | 0,4269 | 0,3007 | 0,5000 | 0,0582 | 0,18 |
| E4 | 2 / 3 | 0,5806 | 0,5615 | 0,4269 | 0,2922 | 0,5000 | 0,0646 | 0,24 |

### Dados reais — fold 00

O fold contém 1.898 produtos de treino e 211 de validação, com 52 positivos na validação. E1–E4 usaram as mesmas partições e as seeds `42`, `123` e `2024`. As 12 execuções atingiram o early stopping 15 épocas após a melhor época. A recarga do checkpoint reproduziu as probabilidades de validação em todas as execuções, com a mesma ordem dos produtos.

| Experimento | Seed | Melhor época / total | ROC-AUC | Log Loss | F1-macro | AP | Balanced Accuracy | Gap | Tempo (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 42 | 3 / 18 | 0,7217 | 0,5086 | 0,4828 | 0,4527 | 0,5226 | 0,0779 | 2,51 |
| E1 | 123 | 3 / 18 | 0,7119 | 0,5132 | 0,4460 | 0,4304 | 0,5033 | 0,0706 | 2,84 |
| E1 | 2024 | 5 / 20 | 0,7344 | 0,5175 | 0,6452 | 0,4866 | 0,6289 | 0,1475 | 2,97 |
| E2 | 42 | 4 / 19 | 0,7117 | 0,5165 | 0,5513 | 0,4391 | 0,5551 | 0,0988 | 3,19 |
| E2 | 123 | 3 / 18 | 0,7118 | 0,5166 | 0,4266 | 0,4208 | 0,4937 | 0,0761 | 3,66 |
| E2 | 2024 | 5 / 20 | 0,7424 | 0,5085 | 0,6383 | 0,4840 | 0,6224 | 0,1368 | 3,85 |
| E3 | 42 | 3 / 18 | 0,7138 | 0,5102 | 0,4266 | 0,4265 | 0,4937 | 0,0680 | 4,21 |
| E3 | 123 | 3 / 18 | 0,7065 | 0,5167 | 0,4647 | 0,4082 | 0,5129 | 0,0735 | 3,48 |
| E3 | 2024 | 5 / 20 | 0,7314 | 0,5111 | 0,6027 | 0,4893 | 0,5936 | 0,1204 | 3,38 |
| E4 | 42 | 3 / 18 | 0,7195 | 0,5081 | 0,5113 | 0,4648 | 0,5355 | 0,0730 | 4,16 |
| E4 | 123 | 3 / 18 | 0,7121 | 0,5151 | 0,4975 | 0,4336 | 0,5290 | 0,0788 | 3,95 |
| E4 | 2024 | 5 / 20 | 0,7339 | 0,5203 | 0,6469 | 0,5100 | 0,6287 | 0,1515 | 4,53 |

| Experimento | ROC-AUC média ± DP entre seeds | Log Loss média | Gap médio | Tempo médio (s) |
|---|---:|---:|---:|---:|
| E1 | 0,7227 ± 0,0113 | 0,5131 | 0,0987 | 2,77 |
| E2 | 0,7219 ± 0,0177 | 0,5138 | 0,1039 | 3,56 |
| E3 | 0,7172 ± 0,0128 | 0,5127 | 0,0873 | 3,69 |
| E4 | 0,7219 ± 0,0111 | 0,5145 | 0,1011 | 4,21 |

Na comparação prioritária, a diferença média de ROC-AUC `E4 − E2` foi `−0,00008`, com diferenças de `+0,00786`, `+0,00036` e `−0,00847` por seed. A diferença média foi `−0,00472` para `E3 − E2` e `−0,00073` para `E2 − E1`. Em todas as execuções reais, o *gap* na última época superou o *gap* na melhor época.

Os resultados descrevem um único fold de desenvolvimento e a dispersão entre inicializações. A avaliação definitiva prevê a comparação pareada por produto no teste reservado, após a definição da partição final com a P1 e o congelamento dos checkpoints pela P5. [Protocolo de avaliação](../README.md#-métricas-de-avaliação)

**Verificação automatizada** — 38 testes passaram, incluindo a validação do fluxo de E3, da aditividade de E4, das contagens e da reconstrução dos modelos pelo checkpoint.
