# P5 — Protocolo do teste reservado

Este protocolo foi definido a partir da validação cruzada de desenvolvimento, antes de gerar previsões no teste reservado. A grade tem dez folds por arquitetura e cinco seeds por fold. A melhor época é a do checkpoint selecionado pela menor Log Loss de validação, com a primeira época em caso de empate. As medianas abaixo foram calculadas sobre essas épocas e conferidas nos históricos em `results/histories/`.

| Arquitetura | Execuções | Mediana da melhor época |
|---|---:|---:|
| E1 | 50 | 4 |
| E2 | 50 | 4 |
| E3 | 50 | 4 |
| E4 | 50 | 4 |
| Geral | 200 | 4 |

## Ajuste final e previsão

- Treinar cada MLP por **4 épocas**, usando a mediana geral como orçamento comum. Reutilizar os hiperparâmetros e as arquiteturas da validação cruzada, inclusive as 16 unidades do ramo de preço de E4. Usar todos os 2.109 produtos de `data/processed/treino_com_preco_padronizado.csv`, excluindo `fold`, `product_id`, `family_id` e `y` das entradas. A coluna `numericas__preco_por_unidade` segue o caminho experimental de cada arquitetura.
- Usar cinco seeds por modelo. Treinar as MLPs com `train_model_fixed` e salvar o checkpoint da quarta época. Ajustar também os três baselines E0 em todos os produtos de desenvolvimento, com Dummy `strategy="prior"` e regressão logística com e sem preço (`C=1`, `solver="lbfgs"`, `max_iter=1000`). Os baselines são determinísticos e seguem o mesmo esquema de arquivos por seed.
- Gerar a probabilidade da classe positiva por produto e seed em `data/processed/teste_com_preco_padronizado.csv`. Para cada modelo e produto, calcular a média aritmética das cinco probabilidades com pesos iguais, antes de aplicar qualquer limiar. Salvar os arquivos individuais e a média com `split="test"`, usando `seed=-1` para identificar a média.
- Se forem calculadas métricas de classificação, atribuir a classe 1 quando a probabilidade média for ≥ 0,5. Usar os rótulos do teste para registrar `y_true` nas previsões e para a avaliação posterior. Congelar épocas, hiperparâmetros, seeds, regra de agregação e limiar.

Os modelos dos folds não podem ser aplicados diretamente ao teste reservado. Cada fold ajustou suas próprias escalas e codificações, então as colunas e a representação numérica podem diferir entre folds. O par de CSVs globais foi processado com as mesmas transformações, ajustadas em todo o desenvolvimento, e é a entrada do ajuste final.

```json
{
  "epochs": 4,
  "seeds": [42, 123, 2024, 7, 99],
  "aggregation": "arithmetic_mean_probability",
  "classification_threshold": 0.5
}
```
