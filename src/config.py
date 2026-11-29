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

# Feature experimental e alvo (P1 confirma)
EXPERIMENTAL_FEATURE = "price_usd"
TARGET = "y_high_rating"

# Treinamento (regras de integração)
SEEDS = [42, 123, 2024]
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 150
PATIENCE = 15
HIDDEN_1 = 64
HIDDEN_2 = 32
DROPOUT = 0.0
CLASSIFICATION_THRESHOLD = 0.5

# Avaliação
BOOTSTRAP_RESAMPLES = 2000

# Formato padronizado de previsões
PREDICTION_COLUMNS = ["product_id", "y_true", "y_prob", "experiment", "seed", "split"]
