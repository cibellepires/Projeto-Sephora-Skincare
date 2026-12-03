# P5 — Marca como segunda feature experimental

## Desenho experimental

As cinco MLPs usaram os dez folds de desenvolvimento, as seeds 42, 123, 2024, 7 e 99 e a configuração do protocolo v2. O treino usou `dropout=0.2`, `weight_decay=1.0`, AdamW, taxa de aprendizado 0,001, lotes de 32 e BCE com logits. O early stopping da CV monitorou a Log Loss de validação, com paciência de 15 e limite de 150 épocas. Os checkpoints correspondem à menor Log Loss de validação de cada execução. [Protocolo v2](p5_protocolo_v2.md)

O bloco de marca foi resolvido em cada fold pelo prefixo `categoricas__brand_name_` e variou de 123 a 126 colunas. As 136 a 139 entradas de `x_base` incluíram o preço por unidade em todos os modelos. E1m ignorou o bloco de marca, E2m o concatenou às entradas, E3m o concatenou após a primeira camada oculta e E4m somou o logit de um ramo de marca independente. Os baselines foram Dummy pela prevalência de treino e regressão logística com e sem marca, com `C=1`. Os três são determinísticos e produziram as mesmas previsões nas cinco seeds para cada fold.

## Controle de capacidade

E4m usou 16 unidades ocultas no ramo de marca. Em E4m_cap, a largura foi escolhida por fold para aproximar a contagem de parâmetros de E2m. Com `k` colunas, E2m acrescenta `64k` pesos ao controle E1m, e o ramo aditivo com largura `h` acrescenta `(k+2)h+1` parâmetros. A largura inteira mais próxima foi **63** em todos os folds. E4m_cap ficou entre **1 e 4 parâmetros acima de E2m**, enquanto E4m teve entre 5.871 e 6.015 parâmetros a menos. A tabela distingue o bloco experimental disponível (`in_exp`) da dimensão efetivamente usada (`in_exp_used`). [Capacidade por fold](../results/analysis/p5_marca_capacidade_por_fold.csv)

E3m ficou sem um controle de capacidade. Teve, em média, 14.945 parâmetros, cerca de 3.994 a menos que E2m, que teve 18.939. O contraste inconclusivo entre E3m e E2m combina a mudança no ponto de integração com essa diferença de capacidade. [Capacidade por fold](../results/analysis/p5_marca_capacidade_por_fold.csv)

## Desempenho OOF

A tabela resume as previsões dos 2.109 produtos de desenvolvimento. A AUC por seed foi calculada depois de reunir as previsões OOF dos dez folds. A coluna de AUC das probabilidades médias e a Log Loss usam a média aritmética das cinco probabilidades de cada produto. As faixas de parâmetros cobrem os dez folds. O Dummy estima a prevalência e tem zero coeficientes livres na contagem apresentada. [Tabela completa, incluindo AUC de cada seed](../results/analysis/p5_marca_cv_resumo.csv)

| Modelo | AUC OOF por seed, média ± DP | AUC das probabilidades médias | Log Loss | Parâmetros, média (faixa) |
|---|---:|---:|---:|---:|
| E1m | 0,7234 ± 0,0015 | 0,7283 | 0,4969 | 10.951,4 (10.881–11.073) |
| E2m | 0,7639 ± 0,0026 | 0,7679 | 0,4749 | 18.938,6 (18.753–19.137) |
| E3m | 0,7583 ± 0,0014 | 0,7631 | 0,4782 | 14.945,0 (14.817–15.105) |
| E4m | 0,7546 ± 0,0027 | 0,7595 | 0,4804 | 12.981,2 (12.882–13.122) |
| E4m_cap | 0,7621 ± 0,0021 | 0,7655 | 0,4768 | 18.940,8 (18.757–19.138) |
| Dummy | 0,4977 ± 0,0000 | 0,4977 | 0,5606 | 0 (0–0) |
| Logística com marca | 0,7511 ± 0,0000 | 0,7511 | 0,4918 | 262,9 (260–266) |
| Logística sem marca | 0,7121 ± 0,0000 | 0,7121 | 0,5130 | 138,1 (137–140) |

O Dummy tem AUC de 0,5 dentro de cada fold. A AUC OOF concatenada é 0,4977 porque as prevalências de treino variam ligeiramente entre folds.

## Contrastes pareados por família

O bootstrap fez 2.000 reamostragens das 2.087 famílias de desenvolvimento, com reposição. Cada sorteio incluiu todos os produtos da família e foi compartilhado por todos os modelos. O estimando é a diferença de AUC OOF entre as probabilidades médias das cinco seeds. Os quatro intervalos são percentis nominais de 95%, sem correção por comparações múltiplas. Eles refletem a variação amostral dos produtos, mantendo fixas as previsões dos modelos já ajustados. [Resultados do bootstrap](../results/analysis/p5_marca_bootstrap.csv)

| Contraste | Δ AUC OOF | IC 95% | Interpretação |
|---|---:|---:|---|
| E2m − E1m | +0,03959 | [+0,02584; +0,05390] | Favorece E2m |
| E3m − E2m | −0,00476 | [−0,01193; +0,00213] | Inconclusivo |
| E4m − E2m | −0,00835 | [−0,01669; −0,00070] | Favorece E2m no IC nominal, achado frágil |
| E4m_cap − E2m | −0,00238 | [−0,00766; +0,00254] | Inconclusivo |

A marca na entrada aumentou a AUC em relação ao controle sem marca no desenvolvimento. Para E4m − E2m, o limite superior do IC nominal ficou a apenas 0,00070 de zero. Junto com os quatro contrastes sem correção, isso torna frágil a indicação favorável a E2m. A diferença observada foi menor com capacidade aproximada, e o contraste E4m_cap − E2m ficou inconclusivo. [Resultados do bootstrap](../results/analysis/p5_marca_bootstrap.csv)

O protocolo v2 fixou o ajuste e a agregação, mas deixou em aberto a margem de equivalência, a hierarquia de contrastes e o critério quantitativo de sucesso do controle positivo de marca. Uma margem como `|ΔAUC| < 0,01` ou uma hierarquia definida após ver os resultados seria uma escolha pós-hoc. Os contrastes desta análise têm interpretação exploratória. [Protocolo v2](p5_protocolo_v2.md)

O DP da AUC por seed de E2m foi 0,00256, da mesma ordem da diferença de −0,00238 entre E4m_cap e E2m na AUC das probabilidades médias. Calculado separadamente por seed, esse contraste teve DP de 0,00299 e mudou de sinal em duas das cinco seeds. O bootstrap manteve os modelos ajustados fixos, então essa variabilidade de treino fica fora dos ICs. Na seed 42, E2 do estudo do preço obteve AUC 0,7637 e E2m obteve 0,7680, uma diferença de 0,0043 apesar do mesmo conjunto de entradas disponível para a fusão inicial. A ordem das colunas concatenadas difere entre os executores, de modo que a mesma seed pode associar pesos iniciais a colunas diferentes. Esse contraste ilustra a sensibilidade da execução e não isola a variação entre seeds. [Resumo do preço v2](../results/analysis/p5_cv_resumo_v2.csv) · [Resumo por seed da marca](../results/analysis/p5_marca_cv_resumo.csv)

## Sensibilidade

A análise de sensibilidade excluiu da avaliação os dois lados de cada par listado em `familias_candidatas_revisao.csv` quando o produto estava no desenvolvimento. Isso retirou 61 produtos e deixou 2.048 previsões por modelo e seed. Os modelos e partições de treino foram os mesmos. E2m manteve a maior AUC das probabilidades médias entre as MLPs (0,7685), seguida de E4m_cap (0,7661). A diferença E2m − E1m foi +0,0401 no subconjunto. [Tabela de sensibilidade](../results/analysis/p5_marca_sensibilidade.csv)

## Limitação do orçamento fixo de seis épocas

As seis épocas foram fixadas pela mediana dos melhores checkpoints na CV do **preço** v2. Na CV da **marca**, recalculei a melhor época e a penalidade da época 6 em cada uma das 50 execuções de cada arquitetura. A penalidade é a Log Loss de validação na época 6 menos a menor Log Loss de validação da mesma execução, com média sobre as 50 diferenças. [Históricos da marca](../results/p5_marca/histories) · [Resumo do preço v2](../results/analysis/p5_cv_resumo_v2.csv)

| Modelo | Melhor época, mediana (faixa) | Execuções com melhor época após a 6 | Log Loss extra média na época 6 |
|---|---:|---:|---:|
| E1m | 8 (3–23) | 28/50 | +0,00774 |
| E2m | 6 (3–16) | 22/50 | +0,01046 |
| E3m | 9,5 (3–21) | 37/50 | +0,01288 |
| E4m | 12 (3–25) | 42/50 | +0,01636 |
| E4m_cap | 10 (3–20) | 39/50 | +0,01181 |

E3m e E4m atingiram seus melhores checkpoints mais tarde e perderam mais Log Loss de validação ao serem limitados à época 6 do que E2m. Isso indica risco de subtreino diferencial no ajuste final, especialmente no contraste E4m − E2m. As previsões OOF vieram do melhor checkpoint de cada execução, enquanto as previsões de teste vieram da época 6 em todas as execuções. A CV apresentada avalia o procedimento com seleção por Log Loss de validação. O teste já gerado avalia o procedimento com orçamento fixo, cujo efeito sobre o contraste de AUC no teste permanece desconhecido. [Históricos da marca](../results/p5_marca/histories) · [Registro](../results/p5_marca/registry.csv)

## Registro e exposição ao teste reservado

A etapa 10b gerou 400 entradas de validação (`split="val"`), sendo 250 treinos de MLP e 150 ajustes de baseline, a partir do commit `f8475a1`. A etapa 10c **já gerou 30 entradas de teste da marca** (`split="test"`), com o código `e8929a8`, o protocolo `8e567bb`, seis épocas fixas e cinco seeds. São 25 previsões por seed e cinco médias aritméticas com `seed=-1`, todas em `results/p5_marca/predictions`. O registro com as 430 entradas tem `git_dirty=False` e foi versionado no commit `530dd84`. Os 42 arquivos `*final*` em `results/predictions` pertencem ao teste anterior de preço v1, incluindo os seus baselines. [Registro da marca](../results/p5_marca/registry.csv) · [Registro do preço v1](../results/registry.csv)

As previsões de teste da marca incluem rótulos e probabilidades. O repositório consultado não contém uma tabela ou relatório de métricas desse teste, nem um registro de que alguém as tenha visto. Portanto, a exposição às métricas permanece **não confirmada**. Esta revisão usou somente históricos e métricas de desenvolvimento para as análises e conferiu a proveniência do teste pelo registro. [Registro da marca](../results/p5_marca/registry.csv)
