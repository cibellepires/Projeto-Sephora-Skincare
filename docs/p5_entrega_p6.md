# Entrega de preço de P5 a P6

O merge de P4 e P5 está no commit `018cffe`. As execuções partiram de `1717378`, com árvore limpa, após o congelamento do protocolo. A rodada preservou as análises históricas de P4, preço v1, preço v2 e marca. [Protocolo congelado](p5_preco_entrega_p6.md)

A CV alinhada ao procedimento final reuniu 200 treinos de E1, E2, E3 e E4-10, 50 treinos de E4-16 como sensibilidade e 30 ajustes de baseline. Todas as MLPs usaram seis épocas fixas. O resumo apresenta uma AUC por seed, média e DP, além das métricas calculadas na média das probabilidades. [Resumo de desenvolvimento](../results/analysis/p5_preco_p6_cv_resumo.csv)

Para P6, o pacote local `results/entrega_p5_p6_preco.zip` inclui o protocolo, as previsões por seed e agregadas, os checkpoints, os históricos, os metadados e a relação dos produtos reservados com suas famílias. O pacote tem uma soma SHA-256 no arquivo adjacente `.zip.sha256`. Os 27 CSVs reservados cobrem os mesmos 528 produtos. Os quatro arquivos com `seed=-1` são as médias das MLPs. Os três baselines usam `seed=42` como identificador convencional de uma execução determinística. [Registro de desenvolvimento e teste](../results/p5_preco_p6/registry.csv)

P6 pode usar as médias por produto para os contrastes da rodada. O primário é E4-10 − E2. E3 − E2 e E2 − E1 são secundários. O limiar de classificação é 0,5 e o pareamento do bootstrap usa as famílias. As métricas e os intervalos do teste ficam com P6.
