"""
Testes unitários para módulo de preprocessing
"""

import pytest
import pandas as pd
import json
from unittest.mock import patch, mock_open
import sys
import os

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import (
    DecisionDataLoader, 
    ApplicantProcessor, 
    JobProcessor, 
    ProspectProcessor,
    TextProcessor
)

class TestDecisionDataLoader:
    
    def test_init(self):
        loader = DecisionDataLoader()
        assert loader.data_path == "data/raw/"
        assert loader.applicants_data is None
    
    @patch("builtins.open", new_callable=mock_open, read_data='{"test": "data"}')
    def test_load_data_success(self, mock_file):
        loader = DecisionDataLoader()
        
        with patch('json.load', return_value={"test": "data"}):
            applicants, vagas, prospects = loader.load_data()
            
        assert applicants == {"test": "data"}
        assert vagas == {"test": "data"}
        assert prospects == {"test": "data"}

class TestApplicantProcessor:
    
    def test_extract_candidate_features(self):
        test_data = {
            "infos_basicas": {
                "codigo_profissional": "12345",
                "nome": "João Silva",
                "email": "joao@test.com"
            },
            "informacoes_profissionais": {
                "titulo_profissional": "Desenvolvedor",
                "conhecimentos_tecnicos": "Python, SQL"
            },
            "cv_pt": "Experiência em desenvolvimento Python"
        }
        
        features = ApplicantProcessor.extract_candidate_features(test_data)
        
        assert features["candidate_id"] == "12345"
        assert features["name"] == "João Silva"
        assert features["email"] == "joao@test.com"
        assert features["cv_text"] == "Experiência em desenvolvimento Python"
    
    def test_process_all_candidates(self):
        test_data = {
            "1": {
                "infos_basicas": {"nome": "Test User"},
                "informacoes_profissionais": {},
                "formacao_e_idiomas": {},
                "cv_pt": ""
            }
        }
        
        df = ApplicantProcessor.process_all_candidates(test_data)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert "name" in df.columns

class TestTextProcessor:
    
    def test_clean_text(self):
        dirty_text = "  Texto com    espaços   múltiplos!@#  "
        clean = TextProcessor.clean_text(dirty_text)
        
        assert clean == "texto com espaços múltiplos"
    
    def test_extract_skills_keywords(self):
        text = "Desenvolvedor Python com experiência em SQL e AWS"
        skills = TextProcessor.extract_skills_keywords(text)
        
        assert "python" in skills
        assert "sql" in skills
        assert "aws" in skills
    
    def test_clean_text_none_input(self):
        result = TextProcessor.clean_text(None)
        assert result == ""

if __name__ == "__main__":
    pytest.main([__file__])