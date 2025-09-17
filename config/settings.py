"""
Configurações centralizadas para Decision AI Recruiter
"""

import os
from pathlib import Path

# Diretórios base
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Configurações de dados
RAW_DATA_PATH = DATA_DIR / "raw"
PROCESSED_DATA_PATH = DATA_DIR / "processed"

# Configurações do modelo
DEFAULT_MODEL_PATH = MODELS_DIR / "improved_matching_model.joblib"
BACKUP_MODEL_PATH = MODELS_DIR / "matching_model.joblib"

# Configurações da API
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))
API_WORKERS = int(os.getenv("API_WORKERS", 1))

# Configurações de logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = LOGS_DIR / "decision_ai.log"

# Configurações de ML
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
MIN_CONFIDENCE_THRESHOLD = 0.5

# Configurações de features
MAX_FEATURES_TFIDF = 1000
NGRAM_RANGE = (1, 2)
MIN_DF = 1

# Thresholds de matching
HIGH_MATCH_THRESHOLD = 0.75
MEDIUM_MATCH_THRESHOLD = 0.50

# Configurações de validação salarial
MIN_SALARY_RANGE = 1000    # R$ 1.000
MAX_SALARY_RANGE = 100000  # R$ 100.000