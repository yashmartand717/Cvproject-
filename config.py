
import os
from pathlib import Path

# Project Root
PROJECT_ROOT = Path(__file__).parent.resolve()

# Directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, CHECKPOINTS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# File Paths
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
VAL_DATA_PATH = PROCESSED_DATA_DIR / "val.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"
LABEL_ENCODER_PATH = PROCESSED_DATA_DIR / "label_encoder.pkl"
TOKENIZER_PATH = PROCESSED_DATA_DIR / "tokenizer.pkl" # For traditional models if needed
METRICS_PATH = PROJECT_ROOT / "metrics.json"
CONFUSION_MATRIX_PATH = PROJECT_ROOT / "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH = PROJECT_ROOT / "classification_report.txt"

# Data Configuration
NUM_CLASSES = 5
MAX_SEQ_LEN = 128
CLASSES = ["Political", "Agricultural", "Population", "Economics", "Technology"]
VOCAB_SIZE = 30000 # For non-BERT embeddings

# Model Hyperparameters
BATCH_SIZE = 32
EPOCHS = 2
LEARNING_RATE_TRANSFORMER = 2e-5
LEARNING_RATE_OTHER = 1e-3
EMBEDDING_DIM = 300 # For CNN/LSTM
HIDDEN_DIM = 256 # For LSTM
FILTERS = 128 # For CNN
KERNEL_SIZES = [3, 4, 5]
DROPOUT = 0.3

# Transformer Configuration
TRANSFORMER_MODEL_NAME = "google/muril-base-cased"

# Ensemble Weights (Weighted Averaging)
# Adjust these based on validation performance
ENSEMBLE_WEIGHTS = {
    "cnn": 0.2,
    "lstm": 0.3,
    "transformer": 0.5
}

# Random Seed
SEED = 42
