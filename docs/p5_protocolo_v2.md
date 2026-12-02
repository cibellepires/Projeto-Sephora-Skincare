# P5 — Protocolo v2

## Seleção no desenvolvimento

A grade da etapa 10a avaliou `dropout ∈ {0.2, 0.5}` e `weight_decay ∈ {1.0, 3.0, 10.0}` em E1–E4, nos dez folds de desenvolvimento, com seed 42. As duas combinações com `weight_decay=1.0` vieram da etapa 7. A configuração comum adotada foi **`dropout=0.2` e `weight_decay=1.0`**, com aumento de AUC OOF e redução de Log Loss OOF nas quatro arquiteturas em relação à v1 (`dropout=0`, `weight_decay=0.01`).

Para substituir a escolha da etapa 7, a alternativa teria de melhorar simultaneamente as duas métricas em cada arquitetura frente à configuração vigente. Com `dropout=0.2`, `weight_decay=3.0` reduziu a Log Loss nas quatro arquiteturas, mas a AUC de E4 caiu 0,00014. A escolha e a estimativa dos ganhos usaram os mesmos folds do relatório, então os ganhos podem ser otimistas. [Grade estendida](../results/analysis/p5_grade_hparams_ext.csv)

## Número de épocas

A CV v2 reuniu 200 execuções, com dez folds e as seeds 42, 123, 2024, 7 e 99 para cada arquitetura. A melhor época de cada execução foi a do checkpoint com menor Log Loss de validação, com a primeira época em caso de empate. O código executado saiu do commit `a8efbedaee6e72bcead68fc8ea5fc03e0aded7e2`, com `git_dirty=False` nas 200 linhas do registro. [Registro da CV v2](../results/analysis/p5_cv_registry_v2.csv)

| Arquitetura | Execuções | Mediana da melhor época | Faixa |
|---|---:|---:|---:|
| E1 | 50 | 6 | 3–14 |
| E2 | 50 | 6 | 3–17 |
| E3 | 50 | 6 | 3–17 |
| E4 | 50 | 6 | 3–20 |
| Geral | 200 | 6 | 3–20 |

O mínimo da perda média de validação, nas dez primeiras épocas exibidas, passou da época 4 na v1 para a época 5 na v2 em todas as arquiteturas. A mediana dos melhores checkpoints individuais foi 6 na v2. Na época 10, o gap médio entre validação e treino passou de 0,346–0,360 na v1 para 0,176–0,184 na v2. As figuras usam 50 execuções por arquitetura, época e configuração. [Curvas de perda](../results/figures/p5_curvas_treino_validacao_v2.png) · [Gap por época](../results/figures/p5_gap_por_epoca_v2.png) · [Resumo OOF](../results/analysis/p5_cv_resumo_v2.csv)

## Ajuste final previsto

Treinar E1–E4 por **seis épocas fixas**, sem validação ou early stopping, nos 2.109 produtos da matriz global de desenvolvimento. Usar as cinco seeds abaixo e a mesma configuração em todas as arquiteturas. Excluir identificadores, rótulo e índice de fold das entradas. Em uma etapa posterior de previsão, calcular a média aritmética com pesos iguais das probabilidades da classe positiva para cada produto. Atribuir classe 1 quando a probabilidade média for ≥ 0,5. As matrizes globais compartilham a codificação e as escalas ajustadas no desenvolvimento completo. [Protocolo v1](p5_protocolo_teste.md)

```json
{
  "dropout": 0.2,
  "weight_decay": 1.0,
  "epochs": 6,
  "seeds": [42, 123, 2024, 7, 99],
  "aggregation": "arithmetic_mean_probability",
  "classification_threshold": 0.5
}
```

## Exposição ao teste reservado

A v1 já gerou arquivos de previsões do teste com rótulos e probabilidades. No repositório consultado, há registro dessas previsões, sem tabela ou relatório de métricas do teste. Portanto, a exposição de alguém às métricas não está documentada e não pode ser confirmada. A etapa 10a usou somente os folds de desenvolvimento e não gerou previsões nem métricas de teste.
