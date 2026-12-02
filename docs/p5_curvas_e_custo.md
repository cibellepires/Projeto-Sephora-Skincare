# P5 — Curvas de aprendizado e custo computacional

## Escopo

A análise usa os históricos e metadados das 200 execuções originais de validação cruzada de desenvolvimento, com dez folds e cinco seeds por arquitetura. Essas execuções usaram `dropout=0` e `weight_decay=0.01`. Cada ponto das épocas 1 a 10 reúne as mesmas 50 execuções da arquitetura, com média aritmética e desvio-padrão amostral (DP). A Log Loss de treino foi medida em modo de avaliação após cada época. O gap de generalização é a Log Loss de validação menos a de treino, calculada por execução antes da agregação. [Dados das curvas](../results/analysis/p5_curvas_resumo.csv)

## Curvas de treino e validação

A Log Loss média de validação atingiu seu mínimo na época 4 nas quatro arquiteturas, entre 0,491 e 0,492. Da época 4 à 10, a perda de treino caiu em todos os modelos, enquanto a perda de validação subiu para 0,569 a 0,574. Esse padrão é compatível com sobreajuste após as primeiras épocas e ajuda a explicar por que o checkpoint selecionado costuma ser anterior à parada do treino. As faixas do gráfico mostram um desvio-padrão acima e abaixo da média, descrevendo a dispersão entre folds e seeds. [Curvas de treino e validação](../results/figures/p5_curvas_treino_validacao.png)

O gap médio passou de 0,009–0,011 na época 1 para 0,346–0,360 na época 10. Na última época exibida, E2 teve o menor gap observado (0,346) e E4, o maior (0,360). E4 também teve a menor perda média de treino nessa época (0,214), com perda de validação de 0,574. As médias e os desvios-padrão descrevem o comportamento das execuções observadas. Uma conclusão inferencial sobre diferenças entre arquiteturas exigiria uma comparação pareada. [Gap por época](../results/figures/p5_gap_por_epoca.png)

## Custo computacional

E1 teve, em média, 18.874,6 parâmetros treináveis. Em relação a E1, as médias de E2, E3 e E4 acrescentaram 64, 32 e 49 parâmetros, respectivamente. Em cada arquitetura, a faixa entre mínimo e máximo foi de 384 parâmetros, decorrente da variação no número de colunas de entrada entre folds.

Os tempos médios por execução foram 9,55 ± 2,25 s em E1, 10,13 ± 2,60 s em E2, 10,83 ± 2,91 s em E3 e 12,34 ± 3,45 s em E4. Os tempos foram medidos em CPU com quatro processos de treino em paralelo e são aproximados. A concorrência por recursos e a duração de cada execução afetam essa comparação.

Em cada arquitetura, a melhor época teve mediana 4 e faixa de 2 a 9. Todas as execuções encerraram por early stopping, após uma mediana de 19 épocas e com faixa de 17 a 24. O treinador completou a janela de paciência de 15 épocas após a última melhora e usou os pesos do checkpoint com menor Log Loss de validação. [Dados de custo computacional](../results/analysis/p5_custo_computacional.csv)
