"""
Funções utilitárias para Decision AI Recruiter
"""

import json
import logging
import os
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional

def load_json_safely(filepath: str) -> Dict[str, Any]:
    """Carrega JSON com tratamento de erro robusto"""
    try:
        if not os.path.exists(filepath):
            logging.warning(f"Arquivo não encontrado: {filepath}")
            return {}
            
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            logging.info(f"JSON carregado com sucesso: {filepath}")
            return data
    except json.JSONDecodeError as e:
        logging.error(f"Erro de JSON em {filepath}: {e}")
        return {}
    except Exception as e:
        logging.error(f"Erro ao carregar {filepath}: {e}")
        return {}

def save_json_safely(data: Dict[str, Any], filepath: str) -> bool:
    """Salva JSON com tratamento de erro"""
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logging.info(f"JSON salvo com sucesso: {filepath}")
        return True
    except Exception as e:
        logging.error(f"Erro ao salvar {filepath}: {e}")
        return False

def setup_logging(level=logging.INFO, log_file: Optional[str] = None, module_name: Optional[str] = None):
    """Configura logging padrão com opção de arquivo e nome do módulo"""
    
    # Criar diretório de logs se não existir
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Configurar handlers
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    # Configurar logging
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True  # Força reconfiguração
    )
    
    # Retornar logger específico se solicitado
    if module_name:
        return logging.getLogger(module_name)
    
    return logging.getLogger()

def current_timestamp() -> str:
    """Retorna timestamp atual formatado"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def validate_model_file(model_path: str) -> bool:
    """Valida se arquivo de modelo existe e é válido"""
    if not os.path.exists(model_path):
        return False
    
    try:
        import joblib
        model_package = joblib.load(model_path)
        required_keys = ['model', 'feature_names']
        return all(key in model_package for key in required_keys)
    except:
        return False

def create_directories(paths: list):
    """Cria diretórios se não existirem"""
    for path in paths:
        os.makedirs(path, exist_ok=True)
        logging.info(f"Diretório criado: {path}")

def format_performance_metrics(metrics: Dict[str, float]) -> str:
    """Formata métricas de performance para exibição"""
    formatted = "MÉTRICAS DE PERFORMANCE:\n"
    for metric, value in metrics.items():
        if isinstance(value, float):
            formatted += f"  {metric}: {value:.3f}\n"
        else:
            formatted += f"  {metric}: {value}\n"
    return formatted

# Constantes úteis
REQUIRED_DIRECTORIES = [
    "data/raw",
    "data/processed", 
    "data/models",
    "logs",
    "app/models"
]

SKILL_KEYWORDS = [
    'python', 'java', 'javascript', 'react', 'angular', 'node', 'vue',
    'sql', 'mongodb', 'postgresql', 'mysql', 'oracle', 'redis',
    'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform',
    'machine learning', 'data science', 'artificial intelligence',
    'deep learning', 'tensorflow', 'pytorch', 'scikit-learn',
    'agile', 'scrum', 'kanban', 'devops', 'ci/cd', 'jenkins'
]