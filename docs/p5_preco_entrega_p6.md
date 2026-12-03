# Protocolo da entrega de preço a P6

O experimento principal usa E1, E2, E3 e **E4-10**, a fusão tardia da P4 com dez unidades no ramo do preço. E4-16 será avaliado apenas em desenvolvimento como análise de sensibilidade à largura. Os registros históricos de preço v1, preço v2 e marca conservam seus próprios protocolos. [Arquiteturas da P4](p4_arquiteturas_fusao.md) · [Protocolo v2](p5_protocolo_v2.md)

Todas as MLPs desta rodada usam seis épocas fixas, AdamW, BCE com logits, lotes de 32, taxa de aprendizado de 0,001, `dropout=0.2` e `weight_decay=1.0`. As matrizes de desenvolvimento usam as transformações específicas de cada fold. O ajuste final usa a matriz global dos 2.109 produtos de desenvolvimento. As seeds são 42, 123, 2024, 7 e 99. Os baselines são Dummy pela prevalência e regressão logística com e sem preço, com `C=1`.

O contraste primário é **E4-10 − E2**, em ROC-AUC. E3 − E2 e E2 − E1 são secundários. A pontuação final de cada MLP é a média aritmética das cinco probabilidades por produto. O limiar para métricas de classificação é 0,5. P5 gera as previsões reservadas e P6 calcula as métricas e os intervalos pareados por família. O registro da rodada deve apontar para um commit limpo e identificar este protocolo.

As previsões reservadas anteriores de preço v1 e marca já foram geradas. A exposição às métricas do teste permanece não confirmada no repositório. A CV de épocas fixas usa os mesmos folds de desenvolvimento do relatório e a configuração v2 foi selecionada nesses folds. Seus ganhos podem ser otimistas. As previsões reservadas desta entrega ficam no pacote para P6.

```json
{
  "epochs": 6,
  "dropout": 0.2,
  "weight_decay": 1.0,
  "seeds": [42, 123, 2024, 7, 99],
  "primary_models": ["E1", "E2", "E3", "E4-10"],
  "sensitivity_model": "E4-16",
  "aggregation": "arithmetic_mean_probability",
  "classification_threshold": 0.5
}
```
