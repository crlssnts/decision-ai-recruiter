"""
Módulo de preprocessamento de dados para o Decision AI Recruiter
Responsável por limpeza, transformação e preparação dos dados
"""

import pandas as pd
import numpy as np
import json
import re
from typing import Dict, List, Tuple, Any, Optional
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DecisionDataLoader:
    """Classe responsável por carregar e organizar dados da Decision"""
    
    def __init__(self, data_path: str = "data/raw/"):
        self.data_path = data_path
        self.applicants_data = None
        self.vagas_data = None
        self.prospects_data = None
        
    def load_data(self) -> Tuple[Dict, Dict, Dict]:
        """Carrega todos os arquivos JSON da Decision"""
        try:
            logger.info("Carregando dados da Decision...")
            
            # Carregar applicants
            with open(f"{self.data_path}applicants.json", 'r', encoding='utf-8') as f:
                self.applicants_data = json.load(f)
            
            # Carregar vagas
            with open(f"{self.data_path}vagas.json", 'r', encoding='utf-8') as f:
                self.vagas_data = json.load(f)
            
            # Carregar prospects
            with open(f"{self.data_path}prospects.json", 'r', encoding='utf-8') as f:
                self.prospects_data = json.load(f)
            
            logger.info(f"Dados carregados: {len(self.applicants_data)} candidatos, "
                       f"{len(self.vagas_data)} vagas, {len(self.prospects_data)} prospects")
            
            return self.applicants_data, self.vagas_data, self.prospects_data
            
        except FileNotFoundError as e:
            logger.error(f"Arquivo não encontrado: {e}")
            raise FileNotFoundError(f"Dados da Decision não encontrados em {self.data_path}")
        except json.JSONDecodeError as e:
            logger.error(f"JSON inválido: {e}")
            raise ValueError(f"Formato JSON inválido nos dados da Decision: {e}")
        except PermissionError as e:
            logger.error(f"Sem permissão para ler arquivo: {e}")
            raise PermissionError(f"Sem permissão para acessar dados em {self.data_path}")
        except Exception as e:
            logger.error(f"Erro inesperado ao carregar dados: {str(e)}")
            raise


class ApplicantProcessor:
    """Processa dados dos candidatos (applicants)"""
    
    @staticmethod
    def extract_candidate_features(applicant_data: Dict) -> Dict[str, Any]:
        """Extrai features estruturadas de um candidato"""
        features = {}
        
        # Informações básicas
        if 'infos_basicas' in applicant_data:
            basics = applicant_data['infos_basicas']
            features.update({
                'candidate_id': basics.get('codigo_profissional', ''),
                'name': basics.get('nome', ''),
                'email': basics.get('email', ''),
                'phone': basics.get('telefone', ''),
                'created_date': basics.get('data_criacao', ''),
                'updated_date': basics.get('data_atualizacao', ''),
                'inserted_by': basics.get('inserido_por', '')
            })
        
        # Informações profissionais
        if 'informacoes_profissionais' in applicant_data:
            prof = applicant_data['informacoes_profissionais']
            features.update({
                'professional_title': prof.get('titulo_profissional', ''),
                'work_area': prof.get('area_atuacao', ''),
                'technical_knowledge': prof.get('conhecimentos_tecnicos', ''),
                'certifications': prof.get('certificacoes', ''),
                'salary_expectation': prof.get('remuneracao', ''),
                'professional_level': prof.get('nivel_profissional', '')
            })
        
        # Formação e idiomas
        if 'formacao_e_idiomas' in applicant_data:
            education = applicant_data['formacao_e_idiomas']
            features.update({
                'education_level': education.get('nivel_academico', ''),
                'english_level': education.get('nivel_ingles', ''),
                'spanish_level': education.get('nivel_espanhol', ''),
                'other_language': education.get('outro_idioma', '')
            })
        
        # CV em português (texto completo para análise)
        features['cv_text'] = applicant_data.get('cv_pt', '')
        
        return features
    
    @staticmethod
    def process_all_candidates(applicants_data: Dict) -> pd.DataFrame:
        """Processa todos os candidatos e retorna DataFrame"""
        candidates_list = []
        
        for candidate_id, candidate_data in applicants_data.items():
            try:
                features = ApplicantProcessor.extract_candidate_features(candidate_data)
                candidates_list.append(features)
            except Exception as e:
                logger.warning(f"Erro ao processar candidato {candidate_id}: {str(e)}")
                continue
        
        df_candidates = pd.DataFrame(candidates_list)
        logger.info(f"Processados {len(df_candidates)} candidatos")
        
        return df_candidates


class JobProcessor:
    """Processa dados das vagas"""
    
    @staticmethod
    def extract_job_features(job_data: Dict) -> Dict[str, Any]:
        """Extrai features estruturadas de uma vaga"""
        features = {}
        
        # Informações básicas
        if 'informacoes_basicas' in job_data:
            basics = job_data['informacoes_basicas']
            features.update({
                'job_title': basics.get('titulo_vaga', ''),
                'client': basics.get('cliente', ''),
                'client_contact': basics.get('solicitante_cliente', ''),
                'company_division': basics.get('empresa_divisao', ''),
                'requisitioner': basics.get('requisitante', ''),
                'responsible_analyst': basics.get('analista_responsavel', ''),
                'contract_type': basics.get('tipo_contratacao', ''),
                'request_date': basics.get('data_requicisao', ''),
                'hiring_deadline': basics.get('limite_esperado_para_contratacao', ''),
                'job_objective': basics.get('objetivo_vaga', ''),
                'job_priority': basics.get('prioridade_vaga', '')
            })
        
        # Perfil da vaga
        if 'perfil_vaga' in job_data:
            profile = job_data['perfil_vaga']
            features.update({
                'country': profile.get('pais', ''),
                'state': profile.get('estado', ''),
                'city': profile.get('cidade', ''),
                'neighborhood': profile.get('bairro', ''),
                'work_location': profile.get('local_trabalho', ''),
                'pcd_specific': profile.get('vaga_especifica_para_pcd', ''),
                'age_range': profile.get('faixa_etaria', ''),
                'work_schedule': profile.get('horario_trabalho', ''),
                'professional_level': profile.get('nivel profissional', ''),
                'education_level': profile.get('nivel_academico', ''),
                'english_level': profile.get('nivel_ingles', ''),
                'spanish_level': profile.get('nivel_espanhol', ''),
                'other_language': profile.get('outro_idioma', ''),
                'work_areas': profile.get('areas_atuacao', ''),
                'main_activities': profile.get('principais_atividades', ''),
                'technical_behavioral_skills': profile.get('competencia_tecnicas_e_comportamentais', ''),
                'additional_observations': profile.get('demais_observacoes', ''),
                'travel_required': profile.get('viagens_requeridas', ''),
                'required_equipment': profile.get('equipamentos_necessarios', '')
            })
        
        # Benefícios
        if 'beneficios' in job_data:
            features['benefits'] = job_data['beneficios']
        
        return features
    
    @staticmethod
    def process_all_jobs(vagas_data: Dict) -> pd.DataFrame:
        """Processa todas as vagas e retorna DataFrame"""
        jobs_list = []
        
        for job_id, job_data in vagas_data.items():
            try:
                features = JobProcessor.extract_job_features(job_data)
                features['job_id'] = job_id
                jobs_list.append(features)
            except Exception as e:
                logger.warning(f"Erro ao processar vaga {job_id}: {str(e)}")
                continue
        
        df_jobs = pd.DataFrame(jobs_list)
        logger.info(f"Processadas {len(df_jobs)} vagas")
        
        return df_jobs


class ProspectProcessor:
    """Processa dados dos prospects (candidatos aplicando para vagas)"""
    
    @staticmethod
    def process_prospects(prospects_data: Dict) -> pd.DataFrame:
        """Processa prospects e cria dataset de interações candidato-vaga"""
        prospects_list = []
        
        for job_title, prospect_info in prospects_data.items():
            job_title_clean = prospect_info.get('titulo', job_title)
            
            for prospect in prospect_info.get('prospects', []):
                try:
                    prospect_record = {
                        'job_title': job_title_clean,
                        'candidate_name': prospect.get('nome', ''),
                        'candidate_code': prospect.get('codigo', ''),
                        'candidate_status': prospect.get('situacao_candidado', ''),
                        'application_date': prospect.get('data_candidatura', ''),
                        'last_update': prospect.get('ultima_atualizacao', ''),
                        'comment': prospect.get('comentario', ''),
                        'recruiter': prospect.get('recrutador', '')
                    }
                    prospects_list.append(prospect_record)
                    
                except Exception as e:
                    logger.warning(f"Erro ao processar prospect: {str(e)}")
                    continue
        
        df_prospects = pd.DataFrame(prospects_list)
        logger.info(f"Processados {len(df_prospects)} prospects")
        
        return df_prospects


class TextProcessor:
    """Processa texto de CVs e descrições de vagas para extração de features"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Limpa texto removendo caracteres especiais e normalizando"""
        if not isinstance(text, str):
            return ""
        
        # Remover caracteres especiais e normalizar espaços
        text = re.sub(r'[^\w\s\-\.]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip().lower()
        
        return text
    
    @staticmethod
    def extract_skills_keywords(text: str) -> List[str]:
        """Extrai keywords de skills técnicas do texto"""
        if not text:
            return []
        
        # Lista de skills técnicas comuns
        technical_skills = [
            'python', 'java', 'javascript', 'react', 'angular', 'node',
            'sql', 'mongodb', 'postgresql', 'mysql', 'oracle',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes',
            'machine learning', 'data science', 'artificial intelligence',
            'agile', 'scrum', 'devops', 'ci/cd', 'git',
            'html', 'css', 'bootstrap', 'vue', 'typescript'
        ]
        
        text_lower = text.lower()
        found_skills = []
        
        for skill in technical_skills:
            if skill in text_lower:
                found_skills.append(skill)
        
        return found_skills


def main():
    """Função principal para teste do módulo"""
    # Teste básico do carregamento
    loader = DecisionDataLoader()
    applicants, vagas, prospects = loader.load_data()
    
    # Processar uma amostra pequena para teste
    sample_applicants = dict(list(applicants.items())[:100])
    sample_vagas = dict(list(vagas.items())[:100])
    
    df_candidates = ApplicantProcessor.process_all_candidates(sample_applicants)
    df_jobs = JobProcessor.process_all_jobs(sample_vagas)
    df_prospects = ProspectProcessor.process_prospects(prospects)
    
    print(f"Teste concluído:")
    print(f"- Candidatos processados: {len(df_candidates)}")
    print(f"- Vagas processadas: {len(df_jobs)}")
    print(f"- Prospects processados: {len(df_prospects)}")


if __name__ == "__main__":
    main()