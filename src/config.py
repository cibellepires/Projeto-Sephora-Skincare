"""Configurações compartilhadas por todos os experimentos."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
CHECKPOINTS = RESULTS / "checkpoints"
PREDICTIONS = RESULTS / "predictions"
HISTORIES = RESULTS / "histories"
FIGURES = RESULTS / "figures"

CV_DIR = DATA_PROCESSED / "validacao_cruzada"  # fold_00 … fold_09 (transformações ajustadas por fold)
DOCS_DIR = DATA_PROCESSED / "documentacao"
N_FOLDS = 10

# Feature experimental e alvo (contrato definido por P1 — ver data/processed/LEIA-ME.txt)
# Preço principal = US$/mL ou US$/g; alternativa de preço total da embalagem: "numericas__price_usd"
EXPERIMENTAL_FEATURE = "numericas__preco_por_unidade"
TARGET = "y"  # 1 se rating >= 4.5
# Colunas que NUNCA entram em X (rastreabilidade / índice de validação)
NON_FEATURE_COLUMNS = ["product_id", "family_id", "y", "fold"]

# Treinamento (regras de integração)
SEEDS = [42, 123, 2024, 7, 99]
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1.0
MAX_EPOCHS = 150
PATIENCE = 15
HIDDEN_1 = 64
HIDDEN_2 = 32
DROPOUT = 0.2
CLASSIFICATION_THRESHOLD = 0.5

# Avaliação
BOOTSTRAP_RESAMPLES = 2000

# Formato padronizado de previsões
PREDICTION_COLUMNS = ["product_id", "y_true", "y_prob", "experiment", "seed", "split"]
