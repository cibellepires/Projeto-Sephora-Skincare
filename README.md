# Projeto Sephora Skincare

> Investigação experimental sobre **a posição de integração de uma característica preditiva em redes neurais MLP** e seu efeito no desempenho, aprendizado e generalização.

**Dataset:** [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)
**Feature experimental (inicial):** preço
**Tarefa supervisionada:** classificação binária — avaliação alta vs. não alta

---

## 👥 Integrantes

| Pessoa | Integrante | Responsabilidade |
|---|---|---|
| P1 | Giovana Faleiro | Preparação e validação dos dados |
| P2 | Cibelle Pires | Análise estatística e seleção da feature |
| P3 | Felipe Rodrigues | Implementação da MLP e integração inicial (E1/E2) |
| P4 | Julia Biancolini | Arquiteturas alternativas (E3/E4) |
| P5 | Gustavo Pires | Execução dos experimentos e baselines (E0) |
| P6 | Yasmin Mageste | Avaliação, comparação estatística e integração |


---

## 🎯 Objetivo

Investigar se a posição em que uma característica preditiva é introduzida em uma rede neural MLP influencia seu desempenho, aprendizado e capacidade de generalização.

**Pergunta de pesquisa:** Introduzir uma característica preditiva nas primeiras camadas, em uma camada intermediária ou em um caminho aditivo independente altera a capacidade de uma MLP de prever avaliações altas?

## 🧪 Hipóteses

- **H1 — Contribuição da feature:** incluir o preço melhora o desempenho em relação à MLP que não recebe essa informação.
- **H2 — Posição de integração:** integrar o preço em diferentes etapas da rede produz diferenças mensuráveis de desempenho e generalização.
- **H3 — Interações entre features:** a integração inicial pode apresentar vantagens quando o preço interage com marca, categoria e atributos.
- **H4 — Generalização:** a arquitetura aditiva tardia pode reduzir o overfitting ao restringir interações complexas, mas essa restrição também pode reduzir a capacidade preditiva.

As hipóteses serão investigadas experimentalmente, sem pressupor que uma arquitetura necessariamente será superior.

---

## 🏗️ Experimentos

| ID | Modelo | Feature experimental | Arquitetura |
|---|---|---|---|
| E0 | Dummy / Regressão logística | Baselines | — |
| E1 | MLP sem preço | Ausente | demais features → 64 → 32 → 1 |
| E2 | Early Fusion | Entrada | demais features + preço → 64 → 32 → 1 |
| E3 | Intermediate Fusion | Após a 1ª camada | demais features → Dense 64 → concat(preço) → Dense 32 → 1 |
| E4 | Late Additive Fusion | Caminho independente até a saída | MLP(demais features) + rede(preço) → soma dos logits → sigmoid |

**Configuração comum de treinamento**

- Perda: `BCEWithLogitsLoss`
- Otimizador: `AdamW`, learning rate inicial `0.001`
- Batch size: `32`
- Early stopping: monitorando Log Loss de validação, paciência `15`, máximo `150` épocas
- 3 seeds por arquitetura (se viável)

---

## 📁 Estrutura do repositório

```
Projeto-Sephora-Skincare/
├── data/
│   ├── raw/              # dados originais (não versionados)
│   ├── processed/        # dataset pré-processado (não versionado)
│   └── splits/           # partições fixas treino/validação/teste — P1
├── notebooks/            # análises exploratórias e estatísticas — P1, P2
├── src/
│   ├── config.py         # caminhos, seeds e hiperparâmetros compartilhados
│   ├── data/             # carregamento, splits e grupos de features — P1
│   ├── analysis/         # análise estatística da feature — P2
│   ├── models/           # MLP base, E1/E2 (P3) e E3/E4 (P4)
│   ├── training/         # loop de treino reutilizável — P3
│   ├── experiments/      # executor único e baselines — P5
│   └── evaluation/       # métricas, bootstrap e gráficos — P6
├── results/
│   ├── checkpoints/      # melhores checkpoints (não versionados)
│   ├── predictions/      # previsões no formato padronizado
│   ├── histories/        # históricos de loss por época
│   └── figures/          # gráficos para relatório e slides
├── reports/              # relatório final e slides — P6
├── requirements.txt
└── README.md
```

---

## 👩‍💻 Divisão de tarefas

### P1 — Preparação e validação dos dados · *Giovana Faleiro*
- [ ] Revisar o dataset de skincare já pré-processado.
- [ ] Confirmar as features utilizadas e a variável-alvo Y (avaliação alta ou não alta).
- [ ] Separar a feature experimental (inicialmente preço) das demais características.
- [ ] Verificar distribuição das classes, valores ausentes e possíveis duplicatas.
- [ ] Disponibilizar partições definitivas de treino, validação e teste, preferencialmente estratificadas.
- [ ] Garantir que as transformações estatísticas sejam ajustadas somente nos dados de treinamento.
- [ ] Verificar se todas as arquiteturas recebem as mesmas informações, variando apenas a forma de integração da feature.

**Entrega:** dataset validado, partições fixas, grupos de features e documentação das entradas e saídas.

### P2 — Análise estatística e seleção da feature · *Cibelle Pires*
- [x] Analisar a relação entre preço e avaliação dos produtos.
- [x] Calcular a correlação de Spearman entre preço e rating original.
- [x] Investigar a associação entre preço e a classe binária.
- [x] Identificar, como análise complementar, outras features com poder preditivo individual relevante.
- [x] Para variáveis categóricas, usar medidas apropriadas (informação mútua, desempenho univariado em validação), sem interpretar códigos de categorias como quantidades.
- [x] Selecionar qualquer feature adicional utilizando somente dados de desenvolvimento.
- [x] Investigar se existem relações diferentes entre preço e avaliação nas categorias de skincare.
- [x] Formular expectativas sobre quais arquiteturas poderiam aprender essas relações.

📄 Resultados: [`reports/p2_analise_estatistica.md`](reports/p2_analise_estatistica.md) · código: `python -m src.analysis.feature_analysis`

**Métricas:** Spearman, intervalos de confiança, informação mútua (quando apropriada) e ROC-AUC univariada.
**Entrega:** análise estatística, gráficos, justificativa da feature experimental e interpretação das possíveis interações.

### P3 — Implementação da MLP e integração inicial · *Felipe Rodrigues*
- [x] Implementar uma MLP base com arquitetura 64 → 32 → 1.
- [x] Configurar `BCEWithLogitsLoss`.
- [x] Utilizar AdamW, learning rate 0,001, batch size 32 e early stopping.
- [x] Implementar treinamento, validação, registro de loss e salvamento do melhor checkpoint.
- [x] Implementar o experimento E1 (sem a feature experimental).
- [x] Implementar o experimento E2 (feature experimental concatenada na entrada).
- [x] Permitir configuração de seed, dropout e quantidade de épocas.
- [x] Disponibilizar o treinamento de forma reutilizável pelas outras arquiteturas.

📄 Guia para P4/P5: [`docs/p3_mlp_trainer.md`](docs/p3_mlp_trainer.md) · código: `python scripts/run_e1_e2.py --synthetic` · testes: `python -m pytest tests -q`

**Entrega:** código reutilizável da MLP, experimentos E1/E2, checkpoints e históricos de treinamento.

### P4 — Arquiteturas alternativas · *Júlia Biancolini*
- [x] Implementar a Intermediate Fusion (E3).
- [x] Implementar a Late Additive Fusion (E4).
- [x] Reutilizar o treinamento, a função de perda e o otimizador definidos pela P3.
- [x] E3: processar as demais features e inserir o preço antes da segunda camada oculta.
- [x] E4: processar o preço em caminho independente e somar sua contribuição ao logit final.
- [x] Documentar o fluxo de dados e as diferenças matemáticas das arquiteturas.
- [x] Registrar o número de parâmetros treináveis de cada modelo.
- [x] Manter dimensões e capacidades aproximadamente comparáveis sempre que possível.

📄 Arquiteturas, reprodução e resultados de validação em [`docs/p4_arquiteturas_fusao.md`](docs/p4_arquiteturas_fusao.md).

📊 Métricas, curvas e comparação pareada nos dez folds em [`reports/p4_validacao_cruzada.md`](reports/p4_validacao_cruzada.md).

**Entrega:** códigos E3/E4, diagramas das arquiteturas e documentação de suas diferenças.

### P5 — Execução dos experimentos e baselines · *Gustavo Pires*
- [ ] Organizar um executor único para E1, E2, E3 e E4.
- [ ] Garantir mesmas partições, perda, otimizador, critérios de parada e orçamento de treinamento.
- [ ] Executar cada arquitetura com três seeds, se viável.
- [ ] Registrar tempo de treinamento, quantidade de parâmetros e melhor época.
- [ ] Salvar as probabilidades previstas e as labels verdadeiras.
- [ ] Implementar Dummy Classifier e regressão logística como referências (E0).
- [ ] Investigar diferenças entre curvas de treinamento e validação.
- [ ] Executar teste com uma segunda feature experimental apenas se os experimentos principais estiverem concluídos.

**Entrega:** execuções completas, checkpoints, curvas de aprendizado, previsões e registro das configurações.

### P6 — Avaliação, comparação estatística e integração · *Yasmin Mageste*
- [ ] Implementar as métricas de desempenho e generalização.
- [ ] Comparar E1, E2, E3 e E4 nas mesmas partições.
- [ ] Calcular diferenças de ROC-AUC entre as arquiteturas.
- [ ] Avaliar o impacto de incluir o preço em relação ao modelo sem preço.
- [ ] Comparar curvas de treinamento e validação para investigar overfitting.
- [ ] Calcular IC 95% por bootstrap pareado (1.000 a 2.000 reamostragens).
- [ ] Preparar gráficos comparativos, matrizes de confusão e tabelas.
- [ ] Organizar a interpretação dos experimentos e as respostas às hipóteses.
- [ ] Integrar os textos do grupo no relatório e montar os slides.

**Entrega:** métricas, comparações quantitativas, intervalos de confiança, conclusões, relatório e apresentação.

---

## 📊 Métricas de avaliação

| # | Métrica | Papel | Interpretação |
|---|---|---|---|
| 1 | **ROC-AUC** | Principal — comparação entre arquiteturas | maior é melhor |
| 2 | **Log Loss** | Secundária — qualidade das probabilidades e seleção de checkpoint | menor é melhor |
| 3 | **F1-Macro** | Secundária — equilíbrio entre classes (limiar 0,5, não ajustado no teste) | maior é melhor |
| 4 | **Average Precision** | Complementar — curva Precision-Recall (comparar com a proporção de positivos) | maior é melhor |
| 5 | **Balanced Accuracy** | Complementar — verifica favorecimento da classe majoritária | maior é melhor |
| 6 | **Generalization Gap** | `LogLoss_validação − LogLoss_treinamento` + curvas de loss | gap positivo e crescente → overfitting |
| 7 | **Complexidade** | parâmetros treináveis, tempo de treino, épocas até early stopping, média ± DP entre seeds | — |

**Comparações prioritárias de ROC-AUC**

- `ΔAUC_preço = AUC(E2) − AUC(E1)` — contribuição preditiva do preço
- `ΔAUC_intermediária = AUC(E3) − AUC(E2)` — efeito da integração intermediária
- `ΔAUC_aditiva = AUC(E4) − AUC(E2)` — efeito da integração aditiva tardia

**Comparação estatística:** bootstrap pareado sobre os produtos de teste, preservando o pareamento entre modelos (e a presença das duas classes, quando adequado). Prioridade: **E2 vs E4**, seguida de **E2 vs E3**. Se o IC da diferença incluir zero, o resultado é **inconclusivo** — não prova de equivalência.

---

## 📅 Cronograma — 4 dias

| Dia | Foco | Meta |
|---|---|---|
| **1** | Implementação paralela — P1: dados/splits · P2: análise estatística · P3: MLP, E1, E2 · P4: E3, E4 · P5: executor, seeds, baselines · P6: métricas e gráficos | Implementações iniciais prontas e contrato de dados definido |
| **2** | Integração e validação — P1: integridade das partições · P2: gráficos e hipóteses · P3/P4: integração com dados reais · P5: treinos preliminares · P6: validação das métricas e tabelas | Todos os experimentos funcionando com o dataset definitivo |
| **3** | Experimentos definitivos — E0–E4, 3 seeds, salvar probabilidades/históricos/checkpoints, métricas, curvas, bootstrap, congelar resultados | Previsões definitivas e avaliação quantitativa concluída |
| **4** | Resultados e apresentação — tabela comparativa, interpretação, generalização × complexidade, diferenças matemáticas das fusões, hipóteses, limitações, relatório e slides | Trabalho científico completo |

---

## 📜 Regras de integração

1. Todos devem utilizar as mesmas definições de X e Y, partições e conjunto de teste.
2. O teste final **não** deverá ser usado para ajustar hiperparâmetros ou selecionar a melhor arquitetura.
3. As três arquiteturas com preço deverão receber exatamente a mesma informação, modificando apenas sua forma de integração.
4. Inicializações e partições deverão ser controladas para permitir comparações reproduzíveis.
5. Early stopping monitorado pela Log Loss de validação, paciência inicial de 15 épocas e limite de 150 épocas.
6. Previsões salvas em formato padronizado com as colunas: `product_id`, `y_true`, `y_prob`, `experiment`, `seed`, `split`.
7. A P6 desenvolve a avaliação em paralelo, utilizando inicialmente dados simulados.
8. O relatório deverá distinguir diferenças de desempenho observadas de conclusões estatisticamente sustentadas.

---

## 🚦 Prioridades em caso de prazo insuficiente

**Indispensáveis**
- E1, E2, E3 e E4
- ROC-AUC, Log Loss, F1-Macro
- Curvas de treinamento e validação
- Comparação quantitativa das arquiteturas

**Importantes, se viáveis**
- Três seeds
- Bootstrap pareado
- Dummy e regressão logística
- Número de parâmetros e tempo de treinamento
- Average Precision e Balanced Accuracy

**Opcionais**
- Segunda feature experimental
- Testes com outras larguras e profundidades
- Análise detalhada de interações por categoria
- Random Forest e outras arquiteturas

---

## 🔬 Prioridade científica principal

Investigar se o estágio de integração de uma feature preditiva afeta a capacidade de aprendizado e generalização da MLP.

A comparação entre **Early Fusion** e **Late Additive Fusion** é central porque investiga duas formas diferentes de representação: uma permite interações livres entre preço e demais características; a outra aprende uma contribuição aditiva separada para o preço. A comparação com **Intermediate Fusion** permite explorar se inserir a informação após uma representação intermediária produz comportamento diferente.

A comparação não isola perfeitamente o efeito da profundidade de inserção: a arquitetura aditiva também impõe uma restrição sobre as interações possíveis. Portanto, as conclusões devem se referir às **estratégias arquiteturais de integração**, e não afirmar que determinada camada é universalmente ideal.

O estudo estará completo quando conseguir demonstrar, com métricas, curvas de aprendizado e comparação estatística, se as estratégias de integração apresentam diferenças mensuráveis e como essas diferenças se relacionam às capacidades representacionais das arquiteturas.

---

## Entrega de P4 e P5 a P6

A entrega integrada usa E4 com dez unidades no experimento principal de preço. O protocolo, o inventário de artefatos e a rodada de desenvolvimento com seis épocas fixas estão documentados no [guia de entrega a P6](docs/p5_entrega_p6.md).

## ⚙️ Como começar

```bash
git clone https://github.com/cibellepires/Projeto-Sephora-Skincare.git
cd Projeto-Sephora-Skincare
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Coloque os arquivos do dataset em `data/raw/` (não são versionados).

### Fluxo de trabalho no Git
- Cada integrante trabalha em uma branch própria (ex.: `p1-dados`, `p3-mlp-e1-e2`).
- Abra um Pull Request para `main` e peça revisão de pelo menos um colega.
- Não versione dados brutos, checkpoints nem arquivos grandes.
