# P2 — Análise estatística e seleção da feature

**Responsável:** Cibelle Pires (P2)
**Dados:** somente desenvolvimento — 2.109 produtos, 2.087 famílias, 524 positivos (24,8%). O teste reservado (528 produtos) **não foi lido**.
**Código:** [`src/analysis/feature_analysis.py`](../src/analysis/feature_analysis.py) — `python -m src.analysis.feature_analysis`
**Tabelas:** [`results/analysis/p2_*.csv`](../results/analysis/) · **Figuras:** [`results/figures/p2_*.png`](../results/figures/)

---

## Resumo para o grupo

1. **Preço por unidade (feature experimental de P1) não tem associação marginal com a avaliação.** Spearman com o rating ρ = −0,04 [−0,08; 0,00]; AUC univariada 0,49 [0,46; 0,52]; informação mútua indistinguível de zero.
2. **Mas dentro de cada categoria a associação é positiva** (ρ combinado = 0,12; 11 de 12 categorias com ρ > 0). O efeito some no agregado porque categorias com preço/unidade alto (olhos, lábios — maquiagem) têm poucas avaliações altas: é um caso de confusão por categoria (paradoxo de Simpson).
3. **Preço da embalagem (`price_usd`) tem associação marginal clara:** ρ = 0,19 [0,14; 0,23], AUC = 0,59 [0,56; 0,62].
4. **Nenhuma das duas versões de preço acrescenta informação ao conjunto das demais features.** Em logística, boosting e nos próprios arquivos de P1, ΔAUC ≈ 0 (IC 95% dentro de ±0,004 na logística). Marca, categorias e highlights já carregam o que o preço sabe.
5. **Não há evidência de interação preço × categoria** que um modelo consiga explorar (ΔAUC da interação ≈ 0; boosting com interações livres também não ganha nada com o preço).
6. **Consequência para o experimento:** a expectativa é ΔAUC_preço = AUC(E2) − AUC(E1) ≈ 0 e diferenças entre E2, E3 e E4 dentro do ruído. O resultado mais provável é **inconclusivo** — o relatório final deve dizer isso, não "equivalente".
7. **Recomendações:** manter `preco_por_unidade` como feature experimental (com `price_usd` como análise de sensibilidade) e, se houver tempo, usar **marca** como segunda feature experimental — é a única com contribuição única significativa em 10/10 folds (ΔAUC = +0,041 [0,025; 0,058]) e funciona como controle positivo.

---

## 1. Métodos

| Pergunta | Medida | Detalhes |
|---|---|---|
| Preço × rating original | Spearman | IC 95% por bootstrap (2.000 reamostragens) **por família** — variantes do mesmo produto saem juntas |
| Preço × classe binária | AUC univariada = P(preço de um positivo > preço de um negativo), Mann-Whitney, rank-bisserial | AUC sem ajuste de direção: < 0,5 indica associação negativa |
| Forma da relação | Taxa de positivos por decil, IC de Wilson | — |
| Poder preditivo individual | ROC-AUC **fora-da-amostra** nos 10 folds de P1 | Logística univariada; cada transformação (log, escala, one-hot, vocabulário de highlights) ajustada **só no treino do fold** |
| Categóricas | Informação mútua com estimador discreto (tabela de contingência) + teste de permutação (200×) | Códigos tratados como rótulos, nunca como quantidades. O nulo por permutação corrige o viés da MI para variáveis com muitos níveis (marca tem 168) |
| Heterogeneidade entre categorias | Spearman por categoria secundária (n ≥ 30), Q de Cochran e I² sobre z de Fisher | — |
| Ganho do preço e interações | ΔAUC e Δlog loss entre modelos aninhados, 10 folds | t pareado com correção de Nadeau-Bengio (folds não são independentes) |
| Seleção de feature adicional | Contribuição única: AUC(modelo completo) − AUC(modelo sem o grupo) | Logística com as mesmas entradas da MLP E2 |

---

## 2. Preço × rating

![Preço vs rating](../results/figures/p2_preco_vs_rating.png)

| Feature | Subconjunto | n | Spearman ρ | IC 95% |
|---|---|---:|---:|---|
| Preço por unidade | todos | 2.109 | −0,039 | [−0,084; 0,003] |
| Preço por unidade | mL | 1.572 | −0,045 | [−0,097; 0,004] |
| Preço por unidade | g | 537 | 0,063 | [−0,024; 0,151] |
| Preço da embalagem | todos | 2.109 | **0,188** | [0,144; 0,228] |
| Preço da embalagem | mL | 1.572 | **0,206** | [0,158; 0,257] |
| Preço da embalagem | g | 537 | **0,159** | [0,072; 0,240] |

A relação com o preço da embalagem é monotônica e fraca a moderada. Com o preço por unidade ela é nula no agregado.

## 3. Preço × classe binária

![Taxa por decil](../results/figures/p2_taxa_alta_por_decil_preco.png)

| Feature | Mediana y=1 | Mediana y=0 | AUC [IC 95%] | Mann-Whitney p |
|---|---:|---:|---|---:|
| Preço por unidade (US$/mL ou g) | 1,93 | 2,13 | 0,490 [0,462; 0,517] | 0,49 |
| Preço da embalagem (US$) | 40 | 35 | **0,592** [0,564; 0,619] | 2,7 × 10⁻¹⁰ |

Por decil, a taxa de avaliações altas sobe de 13% (28 de 221 embalagens até US$ 19) para 36% (75 de 208 acima de US$ 76). Com o preço por unidade, a taxa oscila entre 18% e 33% sem tendência.

![Preço por classe](../results/figures/p2_preco_por_classe.png)

## 4. Relação preço × rating por categoria

![Spearman por categoria](../results/figures/p2_spearman_por_categoria.png)

- **Preço por unidade:** ρ combinado = 0,125; 11 de 12 categorias com ρ > 0 (exceção: Masks, ρ = −0,23, n = 69). IC exclui zero em Cleansers (0,28), Lip (0,22), Treatments (0,14) e Moisturizers (0,13). Heterogeneidade moderada e no limite da significância: Q = 19,3 (gl 11), p = 0,056, I² = 43%.
- **Preço da embalagem:** ρ combinado = 0,146, heterogeneidade baixa (Q = 12,4, p = 0,34, I² = 11%).
- **Por que o preço por unidade "some" no agregado:** as categorias com preço por unidade alto têm poucos positivos (Eye: mediana US$ 6,5/unidade e 10% de positivos; Lip: US$ 7,4/unidade), enquanto as baratas por unidade têm mais positivos (Cleansers: US$ 0,23/unidade e 29%; Moisturizers: US$ 1,17/unidade e 32%). Comparado com produtos **da mesma categoria**, o mais caro tende a ser mais bem avaliado. Entre categorias, o efeito se inverte.
- **Skincare × Makeup:** taxas de positivos de 29% e 20%; ρ(preço/unidade) de 0,05 e 0,07 — sem diferença (Q = 0,19, p = 0,67).

**O que isso implica para as arquiteturas:** o preço por unidade só é informativo **relativo à categoria**. Uma rede precisa combinar preço e categoria para extrair o sinal. As três arquiteturas com preço conseguem isso em princípio:
- **E2 e E3:** o preço entra junto com a categoria nas camadas densas.
- **E4:** como o logit é f(demais) + g(preço) e tudo é treinado conjuntamente, g aprende o efeito do preço **já ajustado** pela categoria. O que E4 não consegue representar é uma inclinação diferente por categoria, e os dados não sustentam que isso exista (ver §6).

## 5. Poder preditivo individual das features

![AUC univariada](../results/figures/p2_auc_univariada.png)

| Feature | AUC fora-da-amostra | DP entre folds | MI (nats) | MI do nulo (média) | p permutação |
|---|---:|---:|---:|---:|---:|
| Highlights (multi-hot) | **0,679** | 0,057 | — | — | — |
| Marca (168 níveis) | **0,652** | 0,047 | 0,104 | 0,044 | 0,005 |
| Categoria terciária (49) | 0,637 | 0,044 | 0,051 | 0,013 | 0,005 |
| Categoria secundária (14) | 0,632 | 0,048 | 0,030 | 0,003 | 0,005 |
| Preço da embalagem | 0,591 | 0,034 | 0,001 | 0,003 | 0,39 |
| Quantidade | 0,548 | 0,037 | 0,030 | 0,003 | 0,005 |
| Categoria primária (2) | 0,543 | 0,036 | 0,006 | 0,000 | 0,005 |
| Preço por unidade | 0,504 | 0,046 | 0,000 | 0,003 | 1,00 |
| Unidade (mL/g) | 0,462 | 0,025 | 0,000 | 0,000 | 0,86 |

![Informação mútua](../results/figures/p2_informacao_mutua.png)

Observações:
- **Splines não melhoram** nenhum dos dois preços: a relação não é não-linear de forma explorável.
- **A MI bruta da marca é inflada:** quase metade (0,044 de 0,104 nats) é viés de alta cardinalidade. O que vale é o excedente sobre o nulo, que continua sendo o maior.
- **O estimador kNN de MI não detecta o sinal de `price_usd`**, embora a AUC detecte. O efeito é fraco e monotônico, e o estimador é ruidoso nessa faixa. Para numéricas, a AUC e o Spearman são as medidas mais confiáveis aqui.
- **AUC < 0,5 da unidade** é o viés negativo conhecido da AUC em validação cruzada para features sem sinal (a MI confirma: p = 0,86). Não indica associação inversa.

**Highlights mais associados à classe** (tabela completa em `p2_highlights_associacao.csv`; q de Benjamini-Hochberg):

| Highlight | n | % alta com | % alta sem |
|---|---:|---:|---:|
| good for: dullness/uneven texture | 401 | 38% | 22% |
| good for: dryness | 312 | 39% | 22% |
| good for: anti-aging | 289 | 39% | 23% |
| niacinamide | 86 | 42% | 24% |
| volumizing | 52 | 2% | 25% |
| lengthening | 46 | 4% | 25% |

Os highlights de skincare de tratamento se associam a notas altas. Os de máscara de cílios, a notas baixas.

## 6. O preço acrescenta algo às demais features?

![Ganho do preço](../results/figures/p2_ganho_auc_preco.png)

| Comparação (10 folds) | ΔAUC | IC 95% | folds com ganho |
|---|---:|---|---:|
| Preço/unidade sobre categoria (aditivo) | +0,009 | [−0,009; 0,026] | 6/10 |
| + interação preço/unidade × categoria | −0,001 | [−0,016; 0,014] | 6/10 |
| Preço/unidade sobre demais — logística | −0,0001 | [−0,003; 0,002] | 5/10 |
| Preço/unidade sobre demais — boosting | −0,004 | [−0,020; 0,012] | 4/10 |
| **Preço/unidade — logística nos arquivos de P1 (análogo E2 vs E1)** | **−0,0002** | **[−0,003; 0,002]** | 5/10 |
| Preço embalagem sobre categoria (aditivo) | +0,018 | [−0,007; 0,043] | 8/10 |
| + interação preço embalagem × categoria | −0,003 | [−0,012; 0,006] | 3/10 |
| Preço embalagem sobre demais — logística | +0,0004 | [−0,003; 0,004] | 5/10 |
| Preço embalagem sobre demais — boosting | −0,0002 | [−0,011; 0,011] | 6/10 |

AUC fora-da-amostra dos modelos completos: logística 0,751 (sem ou com preço), boosting 0,742 sem preço e 0,739 com preço/unidade. O boosting, que modela interações livremente, **não supera** a logística e também não ganha com o preço. Isso é evidência contra H3 neste conjunto de dados.

**Por que o preço da embalagem também não acrescenta:** as demais features já incluem quantidade e unidade, e log(preço da embalagem) ≈ log(preço/unidade) + log(quantidade). Além disso, marca e categoria explicam boa parte do preço.

## 7. Contribuição única de cada grupo e seleção da feature adicional

![Contribuição única](../results/figures/p2_contribuicao_unica_grupos.png)

| Grupo retirado | ΔAUC (completo − sem o grupo) | IC 95% | folds | p |
|---|---:|---|---:|---:|
| **Marca** | **+0,041** | **[0,025; 0,058]** | **10/10** | **0,0003** |
| Highlights | +0,028 | [−0,010; 0,066] | 7/10 | 0,13 |
| Categorias (3 níveis) | +0,025 | [0,003; 0,046] | 10/10 | 0,03 |
| Quantidade | 0,000 | [−0,003; 0,003] | 5/10 | 0,99 |
| Preço por unidade | −0,0001 | [−0,003; 0,002] | 5/10 | 0,95 |
| Unidade | −0,001 | [−0,006; 0,003] | 5/10 | 0,47 |

Seleção feita **apenas com os folds de desenvolvimento**.

---

## 8. Expectativas sobre as hipóteses e arquiteturas

| Hipótese | Expectativa a partir desta análise |
|---|---|
| **H1** (preço melhora E2 vs E1) | **Pouco provável.** O análogo logístico com as entradas exatas de P1 dá ΔAUC = −0,0002 [−0,003; 0,002]. Se a MLP mostrar diferença, é mais provável que seja variação entre seeds do que sinal. |
| **H2** (posição de integração importa) | Diferenças entre E2, E3 e E4 devem ficar **dentro do ruído**. O DP da AUC entre folds é ~0,05. No teste reservado (528 produtos, ~130 positivos), o IC 95% da AUC terá largura de ~±0,05, muito maior que o efeito esperado. |
| **H3** (early fusion explora interações preço × marca/categoria) | Existe uma estrutura condicional (o preço só informa dentro da categoria), mas **sem inclinações diferentes entre categorias que um modelo consiga aproveitar**: interação logística e boosting não ganham nada. Não há motivo para esperar vantagem de E2 sobre E4. |
| **H4** (E4 reduz overfitting) | O preço é uma entrada entre 272. O overfitting será dominado pelos blocos one-hot de marca (168) e highlights. A restrição de E4 sobre uma única entrada dificilmente muda o gap de generalização de forma mensurável. |

**Recomendações**

1. **Feature experimental:** manter `numericas__preco_por_unidade` (já em [`src/config.py`](../src/config.py)). É o preço líquido do tamanho da embalagem; usar `price_usd` misturaria o efeito da quantidade, que já está nas demais features. Rodar `price_usd` (arquivos `*_preco_embalagem_*` de P1) como **análise de sensibilidade**, se houver tempo.
2. **Segunda feature experimental (opcional, P5):** **marca**, por ser a única com contribuição única robusta. Serve como **controle positivo**: se E2, E3 e E4 também não diferirem com uma feature que comprovadamente importa, a conclusão sobre a posição de integração fica mais forte. Cuidado: marca tem 168 colunas one-hot (vs. 1 do preço), então P4 precisa rotear o bloco inteiro e as capacidades não ficam idênticas. Alternativa escalar: um *target encoding* da marca ajustado **dentro do treino de cada fold**.
3. **Para P5/P6:** como o efeito esperado é pequeno, vale comparar E1–E4 também nos 10 folds de desenvolvimento (mais poder que um único teste), além do teste final. O relatório deve tratar IC que inclui zero como **inconclusivo**.
4. **Para P1 / README:** a base tem 46% de maquiagem (967 de 2.109 produtos no desenvolvimento). O README diz "skincare". Vale explicitar isso ou decidir se a maquiagem fica.

## 9. Limitações

- O rating é a média das avaliações (mínimo de 20 reviews), não uma medida de eficácia. O preço é o de catálogo.
- Logística e boosting servem como aproximações do que a MLP consegue extrair. A MLP pode, em tese, encontrar padrões que esses modelos não captam, mas o boosting já cobre interações não lineares.
- O t corrigido de Nadeau-Bengio é aproximado. Os ICs por categoria com n < 100 são largos.
- O estimador kNN de informação mútua tem baixa sensibilidade para efeitos monotônicos fracos.
