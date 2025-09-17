"""
Módulo de Feature Engineering para o Decision AI Recruiter
Cria features inteligentes para matching candidato-vaga
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, List, Tuple, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
import logging
from pathlib import Path
import sys

# Adicionar config ao path
config_path = str(Path(__file__).parent.parent / "config")
if config_path not in sys.path:
    sys.path.insert(0, config_path)

from settings import MAX_FEATURES_TFIDF, NGRAM_RANGE, MIN_DF, MIN_SALARY_RANGE, MAX_SALARY_RANGE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MatchingFeatureEngineer:
    """Classe principal para criação de features de matching"""
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.skill_keywords = [
            'python', 'java', 'javascript', 'react', 'angular', 'node', 'vue',
            'sql', 'mongodb', 'postgresql', 'mysql', 'oracle', 'redis',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform',
            'machine learning', 'data science', 'artificial intelligence',
            'deep learning', 'tensorflow', 'pytorch', 'scikit-learn',
            'agile', 'scrum', 'kanban', 'devops', 'ci/cd', 'jenkins',
            'git', 'github', 'gitlab', 'bitbucket',
            'html', 'css', 'bootstrap', 'sass', 'less',
            'typescript', 'php', 'ruby', 'go', 'rust', 'scala',
            'spark', 'hadoop', 'kafka', 'elasticsearch',
            'microservices', 'api', 'rest', 'graphql',
            'linux', 'windows', 'unix', 'bash', 'powershell', 'django', 
            'flask', 'fastapi', 'spring', 'springboot', 'hibernate',
            '.net', 'c#', 'asp.net', 'react native', 'flutter', 'xamarin',
            'unity', 'unreal', 'blender', 'photoshop', 'figma', 'sketch',
            'jira', 'confluence', 'trello', 'notion', 'slack',
            'firebase', 'supabase', 'mongodb atlas', 'heroku', 'vercel', 'netlify'
        ]
    
    def create_skill_compatibility_features(self, 
                                          candidate_text: str, 
                                          job_requirements: str) -> Dict[str, float]:
        """Cria features de compatibilidade técnica entre candidato e vaga"""
        
        candidate_skills = self._extract_skills_from_text(candidate_text)
        job_skills = self._extract_skills_from_text(job_requirements)
        
        if not candidate_skills and not job_skills:
            return {
                'skill_match_score': 0.0,
                'skill_overlap_count': 0,
                'skill_coverage_ratio': 0.0,
                'candidate_skill_count': 0,
                'job_skill_count': 0
            }
        
        # Calcular intersecção de skills
        skill_intersection = set(candidate_skills).intersection(set(job_skills))
        skill_union = set(candidate_skills).union(set(job_skills))
        
        # Métricas de compatibilidade
        skill_match_score = len(skill_intersection) / len(skill_union) if skill_union else 0
        skill_overlap_count = len(skill_intersection)
        skill_coverage_ratio = len(skill_intersection) / len(job_skills) if job_skills else 0
        
        return {
            'skill_match_score': skill_match_score,
            'skill_overlap_count': skill_overlap_count,
            'skill_coverage_ratio': skill_coverage_ratio,
            'candidate_skill_count': len(candidate_skills),
            'job_skill_count': len(job_skills)
        }
    
    def _extract_skills_from_text(self, text: str) -> List[str]:
        """Extrai skills técnicas de um texto"""
        if not isinstance(text, str):
            return []
        
        text_lower = text.lower()
        found_skills = []
        
        for skill in self.skill_keywords:
            if skill in text_lower:
                found_skills.append(skill)
        
        return found_skills
    
    def create_text_similarity_features(self, 
                                      candidate_text: str, 
                                      job_text: str) -> Dict[str, float]:
        """Cria features de similaridade textual usando abordagem híbrida"""
        
        if not candidate_text or not job_text:
            return {
                'text_similarity_score': 0.0,
                'text_similarity_weighted': 0.0
            }
        
        try:
            # Preparar textos
            candidate_clean = self._clean_text(candidate_text).lower()
            job_clean = self._clean_text(job_text).lower()
            
            # Método 1: Similaridade por palavras-chave técnicas
            keyword_similarity = self._calculate_keyword_similarity(candidate_clean, job_clean)
            
            # Método 2: TF-IDF (se textos suficientemente longos)
            tfidf_similarity = 0.0
            if len(candidate_clean) > 20 and len(job_clean) > 20:
                texts = [candidate_clean, job_clean]
                
                if self.tfidf_vectorizer is None:
                    self.tfidf_vectorizer = TfidfVectorizer(
                        max_features=MAX_FEATURES_TFIDF,
                        stop_words='english',  # Remover stop words
                        ngram_range=NGRAM_RANGE,
                        min_df=MIN_DF
                    )
                
                try:
                    # Tentar usar vectorizer já treinado se possível
                    tfidf_matrix = self.tfidf_vectorizer.transform(texts)
                except:
                    # Fallback: treinar novo vectorizer
                    tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
                
                similarity_matrix = cosine_similarity(tfidf_matrix)
                tfidf_similarity = similarity_matrix[0, 1]
            
            # Combinar ambos os métodos (priorizar keywords para textos técnicos)
            combined_similarity = (keyword_similarity * 0.7) + (tfidf_similarity * 0.3)
            
            # Criar versão ponderada baseada no comprimento
            text_length_factor = min(len(candidate_text), len(job_text)) / 100
            text_similarity_weighted = combined_similarity * min(1.0, text_length_factor)
            
            return {
                'text_similarity_score': float(combined_similarity),
                'text_similarity_weighted': float(text_similarity_weighted)
            }
            
        except Exception as e:
            logger.warning(f"Erro no cálculo de similaridade textual: {str(e)}")
            return {
                'text_similarity_score': 0.0,
                'text_similarity_weighted': 0.0
            }

    def _calculate_keyword_similarity(self, text1: str, text2: str) -> float:
        """Calcula similaridade baseada em palavras-chave técnicas"""
        
        # Extrair palavras importantes (skills + palavras técnicas)
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        # Palavras técnicas importantes
        tech_words = set(self.skill_keywords + ['senior', 'junior', 'pleno', 'desenvolvedor', 'developer', 'engenheiro', 'engineer', 'arquiteto', 'architect'])
        
        # Filtrar apenas palavras técnicas relevantes
        tech_words1 = words1.intersection(tech_words)
        tech_words2 = words2.intersection(tech_words)
        
        if not tech_words1 and not tech_words2:
            return 0.0
        
        # Calcular Jaccard similarity nas palavras técnicas
        intersection = len(tech_words1.intersection(tech_words2))
        union = len(tech_words1.union(tech_words2))
        
        return intersection / union if union > 0 else 0.0
    
    def _clean_text(self, text: str) -> str:
        """Limpa texto para análise"""
        if not isinstance(text, str):
            return ""
        
        # Remover HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        # Remover caracteres especiais mas manter acentos
        text = re.sub(r'[^\w\s\-\.]', ' ', text)
        # Normalizar espaços
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()


class LocationCompatibilityEngineer:
    """Engenheiro de features de compatibilidade geográfica"""
    
    @staticmethod
    def create_location_features(candidate_location: str, 
                               job_location: str) -> Dict[str, Any]:
        """Cria features de compatibilidade geográfica"""
        
        candidate_clean = LocationCompatibilityEngineer._clean_location(candidate_location)
        job_clean = LocationCompatibilityEngineer._clean_location(job_location)
        
        # Extrair componentes de localização
        candidate_parts = LocationCompatibilityEngineer._extract_location_parts(candidate_clean)
        job_parts = LocationCompatibilityEngineer._extract_location_parts(job_clean)
        
        # Calcular compatibilidade
        city_match = candidate_parts['city'] == job_parts['city'] if candidate_parts['city'] and job_parts['city'] else False
        state_match = candidate_parts['state'] == job_parts['state'] if candidate_parts['state'] and job_parts['state'] else False
        
        # Score de compatibilidade geográfica
        location_score = 0.0
        if city_match:
            location_score = 1.0
        elif state_match:
            location_score = 0.6
        elif candidate_parts['country'] == job_parts['country']:
            location_score = 0.3
        
        return {
            'location_compatibility_score': location_score,
            'same_city': city_match,
            'same_state': state_match,
            'candidate_location_clean': candidate_clean,
            'job_location_clean': job_clean
        }
    
    @staticmethod
    def _clean_location(location: str) -> str:
        """Limpa string de localização"""
        if not isinstance(location, str):
            return ""
        location_clean = location.strip().lower()
        if location_clean == "são paulo":
            location_clean = "são paulo, sp"
        return location_clean
    
    @staticmethod
    def _extract_location_parts(location: str) -> Dict[str, str]:
        """Extrai partes da localização (cidade, estado, país)"""
        if not location:
            return {'city': '', 'state': '', 'country': ''}
        
        # Lógica simples para extrair localização brasileira
        parts = [part.strip() for part in location.split(',')]
        
        if len(parts) >= 3:
            return {
                'city': parts[0],
                'state': parts[1],
                'country': parts[2]
            }
        elif len(parts) == 2:
            return {
                'city': parts[0],
                'state': parts[1],
                'country': 'brasil'
            }
        else:
            return {
                'city': parts[0] if parts else '',
                'state': '',
                'country': 'brasil'
            }


class ExperienceCompatibilityEngineer:
    """Engenheiro de features de compatibilidade de experiência"""
    
    @staticmethod
    def create_experience_features(candidate_level: str, 
                                 job_level: str,
                                 candidate_text: str,
                                 candidate_years: int = 0) -> Dict[str, Any]:
        """Cria features de compatibilidade de nível de experiência"""
        
        # Mapear níveis para scores numéricos
        level_mapping = {
            'junior': 1,
            'pleno': 2,
            'senior': 3,
            'especialista': 4,
            'arquiteto': 5,
            'gerente': 4,
            'coordenador': 3,
            'analista': 2,
            'desenvolvedor': 2,
            'consultor': 3
        }
        
        candidate_score = ExperienceCompatibilityEngineer._get_level_score(candidate_level, level_mapping)
        job_score = ExperienceCompatibilityEngineer._get_level_score(job_level, level_mapping)
        
        # Extrair anos de experiência do texto
        years_experience = ExperienceCompatibilityEngineer._extract_years_experience(candidate_text)
        
        # Se temos candidate_years (da API), usar esse valor
        if candidate_years > 0:
            years_experience = candidate_years
        
        # Calcular compatibilidade de nível
        if candidate_score == 0 and job_score == 0:
            level_compatibility = 0.5  # Neutro quando não há informação
        elif candidate_score == 0 and years_experience > 0:
            # Se não temos nível do candidato mas temos anos, estimar o nível
            estimated_candidate_score = ExperienceCompatibilityEngineer._years_to_level_score(years_experience)
            if job_score > 0:
                level_diff = abs(estimated_candidate_score - job_score)
                level_compatibility = max(0.0, 1.0 - (level_diff * 0.2))
            else:
                level_compatibility = 0.5
        elif job_score == 0:
            level_compatibility = 0.5  # Neutro quando não há info da vaga
        else:
            # Ambos têm nível definido
            level_diff = abs(candidate_score - job_score)
            level_compatibility = max(0.0, 1.0 - (level_diff * 0.2))
        
        return {
            'experience_level_compatibility': level_compatibility,
            'candidate_level_score': candidate_score,
            'job_level_score': job_score,
            'extracted_years_experience': years_experience,
            'experience_level_match': candidate_score == job_score if candidate_score > 0 and job_score > 0 else False
        }
    
    @staticmethod
    def _years_to_level_score(years: int) -> int:
        """Converte anos de experiência para score de nível"""
        if years >= 5:
            return 3  # Senior
        elif years >= 2:
            return 2  # Pleno
        else:
            return 1  # Junior
    
    @staticmethod
    def _get_level_score(level_text: str, mapping: Dict[str, int]) -> int:
        """Converte texto de nível em score numérico"""
        if not isinstance(level_text, str):
            return 0
        
        level_clean = level_text.strip().lower()
        
        for key, value in mapping.items():
            if key in level_clean:
                return value
        
        return 0
    
    @staticmethod
    def _extract_years_experience(text: str) -> int:
        """Extrai anos de experiência do texto do CV"""
        if not isinstance(text, str):
            return 0
        
        # Procurar padrões como "5 anos", "3 anos de experiência"
        patterns = [
            r'(\d+)\s+anos?\s+de\s+experiência',
            r'(\d+)\s+anos?\s+atuando',
            r'experiência\s+de\s+(\d+)\s+anos?',
            r'(\d+)\s+anos?\s+na\s+área'
        ]
        
        max_years = 0
        text_lower = text.lower()
        
        for pattern in patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                try:
                    years = int(match)
                    max_years = max(max_years, years)
                except ValueError:
                    continue
        
        return max_years


class SalaryCompatibilityEngineer:
    """Engenheiro de features de compatibilidade salarial"""
    
    @staticmethod
    def create_salary_features(candidate_expectation: str, 
                             job_comment: str) -> Dict[str, Any]:
        """Cria features de compatibilidade salarial"""
        
        candidate_salary = SalaryCompatibilityEngineer._extract_salary(candidate_expectation)
        job_salary = SalaryCompatibilityEngineer._extract_salary(job_comment)
        
        # Calcular compatibilidade salarial
        if candidate_salary > 0 and job_salary > 0:
            salary_ratio = min(candidate_salary, job_salary) / max(candidate_salary, job_salary)
            salary_compatibility = salary_ratio
            salary_diff_percent = abs(candidate_salary - job_salary) / max(candidate_salary, job_salary)
        else:
            salary_compatibility = 0.5  # Neutro quando não há informação
            salary_diff_percent = 0.0
        
        return {
            'salary_compatibility_score': salary_compatibility,
            'candidate_salary_extracted': candidate_salary,
            'job_salary_extracted': job_salary,
            'salary_diff_percent': salary_diff_percent,
            'salary_match_available': candidate_salary > 0 and job_salary > 0
        }
    
    @staticmethod
    def _extract_salary(text: str) -> float:
        """Extrai valor salarial do texto"""
        if not isinstance(text, str):
            return 0.0
        
        # Padrões para extrair salário
        patterns = [
            r'R\$\s*(\d{1,3}(?:\.\d{3})*(?:,\d{2})?)',
            r'(\d{1,3}(?:\.\d{3})*(?:,\d{2})?)\s*reais',
            r'salário.*?(\d{1,3}(?:\.\d{3})*)',
            r'(\d{1,2}(?:\.\d{3})*)\s*/\s*mês',
            r'(\d{1,2}(?:\.\d{3})*)\s*mensal'
        ]
        
        text_clean = text.replace('R$', '').replace(',', '.')
        
        for pattern in patterns:
            matches = re.findall(pattern, text_clean)
            for match in matches:
                try:
                    # Remover pontos (milhares) e converter
                    salary_str = match.replace('.', '')
                    salary = float(salary_str)
                    
                    # Validar se está em um range razoável
                    if MIN_SALARY_RANGE <= salary <= MAX_SALARY_RANGE:
                        return salary
                except ValueError:
                    continue
        
        return 0.0


class CombinedFeatureEngineer:
    """Classe principal que combina todos os engenheiros de features"""
    
    def __init__(self):
        self.matching_engineer = MatchingFeatureEngineer()
        self.location_engineer = LocationCompatibilityEngineer()
        self.experience_engineer = ExperienceCompatibilityEngineer()
        self.salary_engineer = SalaryCompatibilityEngineer()
    
    def create_all_features(self, 
                          candidate_data: Dict, 
                          job_data: Dict,
                          prospect_data: Optional[Dict] = None) -> Dict[str, Any]:
        """Cria todas as features de matching para um par candidato-vaga"""
        
        features = {}
        
        # Features de compatibilidade técnica
        candidate_text = candidate_data.get('cv_text', '') + ' ' + candidate_data.get('technical_knowledge', '')
        job_text = job_data.get('main_activities', '') + ' ' + job_data.get('technical_behavioral_skills', '')
        
        skill_features = self.matching_engineer.create_skill_compatibility_features(
            candidate_text, job_text
        )
        features.update(skill_features)
        
        # Features de similaridade textual
        text_features = self.matching_engineer.create_text_similarity_features(
            candidate_text, job_text
        )
        features.update(text_features)
        
        # Features de localização
        candidate_location = candidate_data.get('location', f"{candidate_data.get('city', '')}, {candidate_data.get('state', '')}")
        job_location = job_data.get('location', f"{job_data.get('city', '')}, {job_data.get('state', '')}")
        
        location_features = self.location_engineer.create_location_features(
            candidate_location, job_location
        )
        features.update(location_features)
        
        # Features de experiência
        experience_features = self.experience_engineer.create_experience_features(
            candidate_data.get('professional_level', ''),
            job_data.get('job_level', job_data.get('professional_level', '')),
            candidate_text,
            candidate_data.get('experience_years', 0)
        )
        features.update(experience_features)
        
        # Features de salário (se disponível nos prospects)
        if prospect_data:
            salary_features = self.salary_engineer.create_salary_features(
                candidate_data.get('salary_expectation', ''),
                prospect_data.get('comment', '')
            )
            features.update(salary_features)
        
        # Feature combinada final
        features['overall_compatibility_score'] = self._calculate_overall_score(features)
        
        return features
    
    def _calculate_overall_score(self, features: Dict[str, Any]) -> float:
        """Calcula score geral de compatibilidade"""
        
        # Pesos para diferentes aspectos
        weights = {
            'skill_match_score': 0.3,
            'text_similarity_score': 0.2,
            'location_compatibility_score': 0.2,
            'experience_level_compatibility': 0.2,
            'salary_compatibility_score': 0.1
        }
        
        total_score = 0.0
        total_weight = 0.0
        
        for feature, weight in weights.items():
            if feature in features and features[feature] is not None:
                total_score += features[feature] * weight
                total_weight += weight
        
        return total_score / total_weight if total_weight > 0 else 0.0


def main():
    """Função de teste do módulo"""
    
    # Dados de exemplo
    candidate_example = {
        'cv_text': 'Desenvolvedor Python com 5 anos de experiência em Django, AWS, SQL e machine learning',
        'technical_knowledge': 'Python, Django, AWS, PostgreSQL, Docker',
        'professional_level': 'Pleno',
        'salary_expectation': 'R$ 8.000,00',
        'city': 'São Paulo',
        'state': 'SP'
    }
    
    job_example = {
        'main_activities': 'Desenvolvimento de aplicações Python, trabalho com APIs REST, AWS e bancos de dados',
        'technical_behavioral_skills': 'Python, Django, AWS, SQL, experiência com Docker preferencial',
        'professional_level': 'Pleno',
        'city': 'São Paulo',
        'state': 'SP'
    }
    
    prospect_example = {
        'comment': 'Candidato aprovado - R$ 7.500,00 CLT'
    }
    
    # Testar feature engineering
    engineer = CombinedFeatureEngineer()
    features = engineer.create_all_features(candidate_example, job_example, prospect_example)
    
    print("Feature Engineering - Teste:")
    for key, value in features.items():
        print(f"  {key}: {value}")
    
    print(f"\nScore geral de compatibilidade: {features['overall_compatibility_score']:.3f}")


if __name__ == "__main__":
    main()