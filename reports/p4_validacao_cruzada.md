# P4 — Comparação das estratégias de fusão em validação cruzada

## Protocolo

Foram treinadas as quatro MLPs nos dez folds de desenvolvimento da P1, com as seeds `42`, `123` e `2024`. O desenvolvimento contém 2.109 produtos de 2.087 famílias, dos quais 524 têm avaliação alta (`24,85%`). E1–E4 usaram os mesmos rótulos, partições e matrizes `com_preco_padronizado`. E1 ignora o preço, e E2–E4 recebem o mesmo preço por unidade. As transformações de cada fold foram ajustadas no treino correspondente. [Protocolo da P1](../data/processed/LEIA-ME.txt) · [Arquiteturas e hiperparâmetros](../docs/p4_arquiteturas_fusao.md)

Cada execução usou o `Trainer` da P3, `BCEWithLogitsLoss`, AdamW (`lr=0,001`, `weight_decay=0,01`), batch 32, ReLU, dropout zero e early stopping por Log Loss de validação, com paciência 15 e máximo de 150 épocas. A melhor época variou de 2 a 9. Foram ajustadas duas referências por fold com o mesmo treino. O Dummy usa a prevalência de treino, e a regressão logística usa a matriz completa com preço e `C=1`. O total foi de 120 treinos de MLP e 20 ajustes de referência.

## Medidas e incerteza

Para cada seed, as previsões de validação dos dez folds formam um conjunto *out-of-fold* (OOF) com exatamente uma previsão por produto. As métricas OOF das MLPs são apresentadas como média das três seeds. F1-macro e Balanced Accuracy usam limiar `0,5`. A AUC média por fold dá o mesmo peso aos folds e usa apenas comparações entre produtos avaliados pelo mesmo modelo ajustado.

Na comparação principal, calculou-se a diferença de ROC-AUC OOF entre E4 e E2, com média sobre as seeds. O IC percentil de 95% usa 2.000 reamostragens de `family_id`, com reposição dentro de cada fold. Produtos da mesma família são preservados juntos, e cada réplica usa os mesmos pesos de reamostragem para todos os modelos e seeds. E3 × E2 e E2 × E1 são comparações complementares. Os intervalos refletem a variação entre famílias, condicionada aos modelos já ajustados. A mesma validação determinou o checkpoint e forneceu as previsões OOF, de modo que o desempenho de desenvolvimento pode ser otimista.

## Desempenho preditivo

| Experimento | ROC-AUC OOF | ROC-AUC média por fold | Log Loss OOF | F1-macro OOF | AP OOF | Balanced Accuracy OOF |
|---|---:|---:|---:|---:|---:|---:|
| E0 — Dummy | 0,4977 | 0,5000 | 0,5606 | 0,4291 | 0,2475 | 0,5000 |
| E0 — Regressão logística | 0,7512 | 0,7535 | 0,4918 | 0,6180 | 0,4856 | 0,6073 |
| E1 — MLP sem preço | 0,7581 | 0,7572 | 0,4827 | 0,6095 | 0,4903 | 0,5998 |
| E2 — Early Fusion | 0,7576 | 0,7573 | 0,4830 | 0,6178 | 0,4891 | 0,6062 |
| E3 — Intermediate Fusion | 0,7587 | 0,7575 | 0,4818 | 0,6113 | 0,4974 | 0,6016 |
| E4 — Late Additive Fusion | 0,7603 | 0,7596 | 0,4819 | 0,6181 | 0,5011 | 0,6064 |

E4 teve as maiores ROC-AUC e AP descritivas. E3 teve a menor Log Loss, com diferença inferior a `0,0002` em relação a E4. A regressão logística ficou próxima das MLPs e atingiu Balanced Accuracy semelhante à de E2 e E4. No Dummy, a AUC é `0,5` em cada fold. A AUC agregada de `0,4977` decorre de diferenças nas prevalências de treino entre folds.

| Comparação | Δ ROC-AUC OOF | IC 95% pareado | Folds com Δ ROC-AUC positivo |
|---|---:|---:|---:|
| E4 − E2 | +0,00271 | [−0,00116 a +0,00653] | 6/10 |
| E3 − E2 | +0,00111 | [−0,00239 a +0,00429] | 3/10 |
| E2 − E1 | −0,00052 | [−0,00414 a +0,00301] | 6/10 |

A contagem de folds usa a diferença média das três seeds dentro de cada fold. E4 teve AUC OOF maior que E2 nas três seeds, mas os três intervalos abrangem zero. Os dados de desenvolvimento deixam inconclusivas a contribuição do preço em E2 (H1) e as diferenças entre estratégias de integração (H2). O contraste E2 × E4 abrange simultaneamente o momento da fusão e a restrição aditiva. Ele permite comparar as estratégias completas, com alcance limitado para interpretar interações de preço com marca, categoria ou atributos (H3).

## Aprendizado, generalização e custo

![Curvas médias de Log Loss de treino e validação para E1–E4](../results/figures/p4_cv_log_loss.png)

Cada curva é a média de 30 execuções, limitada às 17 primeiras épocas, presentes em todas as execuções. A curva média de validação teve seu mínimo na época 4 nos quatro modelos. Depois, a perda de treino continuou caindo e a de validação subiu. As 120 execuções terminaram com *gap* maior que o do checkpoint restaurado, um padrão de sobreajuste que reforça a importância do early stopping.

| Experimento | Parâmetros treináveis (mín.–máx.) | Melhor época média | Gap médio no checkpoint | Tempo médio (s) |
|---|---:|---:|---:|---:|
| E1 | 18.689–19.073 | 4,30 | 0,0835 | 3,86 |
| E2 | 18.753–19.137 | 4,37 | 0,0849 | 3,86 |
| E3 | 18.721–19.105 | 4,47 | 0,0831 | 3,82 |
| E4 | 18.720–19.104 | 4,47 | 0,0913 | 4,49 |

E4 apresentou perda de validação ligeiramente menor na última época comum, mas teve *gap* médio maior no checkpoint do que E2 (`0,0913` contra `0,0849`). Os dois indicadores apontam em direções diferentes, deixando inconclusiva a hipótese de redução de sobreajuste pela via aditiva (H4). As quatro MLPs mantiveram contagens próximas dentro de cada fold. No ambiente usado, E4 teve o maior tempo médio de treino.

A análise cobre os dez folds de desenvolvimento. A avaliação confirmatória nos 528 produtos reservados depende de definir a partição final compartilhada com a P1 ou de acordar um protocolo de ajuste final com a P5. Em ambos os casos, a seleção do procedimento ocorre antes de abrir as previsões do teste. [Protocolo da P1](../data/processed/LEIA-ME.txt)

## Reprodução e artefatos

Os comandos a seguir são executados na raiz do repositório com as dependências de `requirements.txt` instaladas.

```bash
python scripts/run_fusion_cv.py --output-dir results/p4_cv --jobs 4
python scripts/analyze_fusion_cv.py --input-dir results/p4_cv
python -m pytest tests -q
```

As execuções usaram Python 3.12.14, PyTorch 2.15.0+cpu, scikit-learn 1.9.1 e Matplotlib 3.11.2. O treinamento usou uma thread do PyTorch por processo, com até quatro folds em paralelo. Os tempos registrados são descritivos desse ambiente. A primeira linha de comando produz os checkpoints, históricos e previsões por fold. A segunda consolida e valida as previsões contra o manifesto da P1.

- [Métricas por fold e seed](../results/analysis/p4_cv_folds.csv)
- [Métricas OOF por seed](../results/analysis/p4_cv_oof.csv)
- [Diferenças de ROC-AUC com IC 95%](../results/analysis/p4_cv_bootstrap.csv)
- [Curvas médias em CSV](../results/analysis/p4_cv_curvas.csv)
- [Previsões OOF em CSV compactado](../results/predictions/p4_cv_oof.csv.gz)
