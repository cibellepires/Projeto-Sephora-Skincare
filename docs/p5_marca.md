# P5 — Marca como segunda feature experimental

## Desenho experimental

As cinco MLPs usaram os dez folds de desenvolvimento, as seeds 42, 123, 2024, 7 e 99 e a configuração do protocolo v2. O treino usou `dropout=0.2`, `weight_decay=1.0`, AdamW, taxa de aprendizado 0,001, lotes de 32 e BCE com logits. O early stopping da CV monitorou a Log Loss de validação, com paciência de 15 e limite de 150 épocas. Os checkpoints correspondem à menor Log Loss de validação de cada execução. [Protocolo v2](p5_protocolo_v2.md)

O bloco de marca foi resolvido em cada fold pelo prefixo `categoricas__brand_name_` e variou de 123 a 126 colunas. As 136 a 139 entradas de `x_base` incluíram o preço por unidade em todos os modelos. E1m ignorou o bloco de marca, E2m o concatenou às entradas, E3m o concatenou após a primeira camada oculta e E4m somou o logit de um ramo de marca independente. Os baselines foram Dummy pela prevalência de treino e regressão logística com e sem marca, com `C=1`. Os três são determinísticos e produziram as mesmas previsões nas cinco seeds para cada fold.

## Controle de capacidade

E4m usou 16 unidades ocultas no ramo de marca. Em E4m_cap, a largura foi escolhida por fold para aproximar a contagem de parâmetros de E2m. Com `k` colunas, E2m acrescenta `64k` pesos ao controle E1m, e o ramo aditivo com largura `h` acrescenta `(k+2)h+1` parâmetros. A largura inteira mais próxima foi **63** em todos os folds. E4m_cap ficou entre **1 e 4 parâmetros acima de E2m**, enquanto E4m teve entre 5.871 e 6.015 parâmetros a menos. A tabela distingue o bloco experimental disponível (`in_exp`) da dimensão efetivamente usada (`in_exp_used`). [Capacidade por fold](../results/analysis/p5_marca_capacidade_por_fold.csv)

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

O bootstrap fez 2.000 reamostragens das 2.087 famílias de desenvolvimento, com reposição. Cada sorteio incluiu todos os produtos da família e foi compartilhado por todos os modelos. O estimando é a diferença de AUC OOF entre as probabilidades médias das cinco seeds. Os intervalos são percentis de 95% por contraste, condicionados às previsões OOF e aos modelos ajustados. [Resultados do bootstrap](../results/analysis/p5_marca_bootstrap.csv)

| Contraste | Δ AUC OOF | IC 95% | Interpretação |
|---|---:|---:|---|
| E2m − E1m | +0,03959 | [+0,02584; +0,05390] | Favorece E2m |
| E3m − E2m | −0,00476 | [−0,01193; +0,00213] | Inconclusivo |
| E4m − E2m | −0,00835 | [−0,01669; −0,00070] | Favorece E2m |
| E4m_cap − E2m | −0,00238 | [−0,00766; +0,00254] | Inconclusivo |

A marca na entrada aumentou a AUC em relação ao controle sem marca. A fusão inicial também superou o ramo aditivo padrão no contraste pareado. A diferença observada foi menor com capacidade aproximada e esse contraste foi inconclusivo. A comparação entre os dois tamanhos de ramo é descritiva.

## Sensibilidade e proveniência

A análise de sensibilidade excluiu da avaliação os dois lados de cada par listado em `familias_candidatas_revisao.csv` quando o produto estava no desenvolvimento. Isso retirou 61 produtos e deixou 2.048 previsões por modelo e seed. Os modelos e partições de treino foram os mesmos. E2m manteve a maior AUC das probabilidades médias entre as MLPs (0,7685), seguida de E4m_cap (0,7661). A diferença E2m − E1m foi +0,0401 no subconjunto. [Tabela de sensibilidade](../results/analysis/p5_marca_sensibilidade.csv)

O registro documenta 250 treinamentos de MLP e 150 ajustes de baseline, todos com `split="val"` e `git_dirty=False`. Os modelos foram executados a partir do commit `f8475a1` na branch `p5-marca`. As previsões por seed, históricos das MLPs, metadados e checkpoints estão na pasta de execução `results/p5_marca`. A etapa usou apenas desenvolvimento e não gerou previsões no teste reservado. [Registro](../results/p5_marca/registry.csv)
