"""
VERSÃO ORIGINAL - Primeira iteração do modelo
AUC: ~0.59 - Baseline para comparação
Mantido para demonstrar processo evolutivo
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
from datetime import datetime
import logging
import re

from preprocessing import DecisionDataLoader, ApplicantProcessor, JobProcessor, ProspectProcessor
from feature_engineering import CombinedFeatureEngineer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MatchingDatasetBuilder:
    """Constrói dataset de treino a partir dos dados da Decision"""
    
    def __init__(self):
        self.feature_engineer = CombinedFeatureEngineer()
        self.data_loader = DecisionDataLoader()
    
    def build_training_dataset(self, sample_size: Optional[int] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Constrói dataset de treino com features e targets"""
        
        logger.info("Carregando dados da Decision...")
        applicants_data, vagas_data, prospects_data = self.data_loader.load_data()
        
        # Processar dados estruturados
        logger.info("Processando candidatos e vagas...")
        df_candidates = ApplicantProcessor.process_all_candidates(applicants_data)
        df_jobs = JobProcessor.process_all_jobs(vagas_data)
        df_prospects = ProspectProcessor.process_prospects(prospects_data)
        
        # Criar mapeamento candidato -> código
        candidate_name_to_id = dict(zip(df_candidates['name'], df_candidates['candidate_id']))
        
        # Preparar dataset de training
        training_examples = []
        
        logger.info("Criando exemplos de treino...")
        processed_count = 0
        
        for _, prospect in df_prospects.iterrows():
            candidate_name = prospect['candidate_name']
            candidate_code = prospect['candidate_code']
            
            # Encontrar dados do candidato
            candidate_data = None
            if candidate_code in applicants_data:
                candidate_data = ApplicantProcessor.extract_candidate_features(
                    applicants_data[candidate_code]
                )
            
            if not candidate_data:
                continue
            
            # Encontrar vaga correspondente (busca por título similar)
            job_title = prospect['job_title']
            matching_job = self._find_matching_job(job_title, df_jobs)
            
            if matching_job is None:
                continue
            
            # Criar features de matching
            try:
                features = self.feature_engineer.create_all_features(
                    candidate_data, 
                    matching_job,
                    {
                        'comment': prospect['comment'],
                        'status': prospect['candidate_status']
                    }
                )
                
                # Definir target baseado no status
                target = self._define_target(prospect['candidate_status'])
                
                # Adicionar metadados
                features.update({
                    'candidate_id': candidate_code,
                    'job_title': job_title,
                    'prospect_status': prospect['candidate_status'],
                    'target': target
                })
                
                training_examples.append(features)
                processed_count += 1
                
                if sample_size and processed_count >= sample_size:
                    break
                    
                if processed_count % 1000 == 0:
                    logger.info(f"Processados {processed_count} exemplos...")
                    
            except Exception as e:
                logger.warning(f"Erro ao processar exemplo: {str(e)}")
                continue
        
        # Converter para DataFrame
        df_training = pd.DataFrame(training_examples)
        logger.info(f"Dataset criado com {len(df_training)} exemplos")
        
        # Definir colunas numéricas para treino (apenas features que sabemos serem numéricas)
        numeric_columns = ['skill_match_score', 'skill_overlap_count', 'skill_coverage_ratio', 
                          'candidate_skill_count', 'job_skill_count', 'text_similarity_score',
                          'text_similarity_weighted', 'location_compatibility_score',
                          'experience_level_compatibility', 'candidate_level_score', 
                          'job_level_score', 'extracted_years_experience',
                          'salary_compatibility_score', 'candidate_salary_extracted',
                          'job_salary_extracted', 'salary_diff_percent', 'overall_compatibility_score']
        
        # Manter apenas colunas numéricas disponíveis
        available_numeric_cols = [col for col in numeric_columns if col in df_training.columns]
        
        # Criar dataset limpo apenas com features numéricas
        feature_columns = available_numeric_cols
        X = df_training[feature_columns].fillna(0)  # Preencher NaN com 0
        y = df_training['target']
        
        logger.info(f"Features: {len(feature_columns)}")
        logger.info(f"Distribuição target: {y.value_counts().to_dict()}")
        
        return X, y
    
    def _find_matching_job(self, job_title: str, df_jobs: pd.DataFrame) -> Optional[Dict]:
        """Encontra vaga correspondente por título"""
        
        # Busca exata primeiro (escapar caracteres especiais para regex)
        try:
            exact_matches = df_jobs[df_jobs['job_title'].str.contains(re.escape(job_title), case=False, na=False)]
        except:
            exact_matches = pd.DataFrame()  # Se falhar, usar DataFrame vazio
        
        if not exact_matches.empty:
            return exact_matches.iloc[0].to_dict()
        
        # Busca por palavras-chave
        job_words = job_title.lower().split()
        best_match = None
        best_score = 0
        
        for _, job in df_jobs.iterrows():
            if pd.isna(job['job_title']):
                continue
                
            job_title_words = job['job_title'].lower().split()
            common_words = set(job_words).intersection(set(job_title_words))
            score = len(common_words) / max(len(job_words), 1)
            
            if score > best_score and score >= 0.3:  # Pelo menos 30% de overlap
                best_score = score
                best_match = job.to_dict()
        
        return best_match
    
    def _define_target(self, status: str) -> int:
        """Define target baseado no status do prospect"""
        
        if not isinstance(status, str):
            return 0
        
        status_lower = status.lower()
        
        # Targets positivos (sucesso)
        positive_statuses = [
            'aprovado', 'contratado', 'aceito', 'selecionado',
            'encaminhado ao requisitante', 'cliente', 'finalizado'
        ]
        
        # Targets negativos (insucesso)
        negative_statuses = [
            'reprovado', 'rejeitado', 'descartado', 'cancelado',
            'não aprovado', 'inadequado'
        ]
        
        for pos_status in positive_statuses:
            if pos_status in status_lower:
                return 1
        
        for neg_status in negative_statuses:
            if neg_status in status_lower:
                return 0
        
        # Default para status neutros/indefinidos
        return 0


class MatchingModelTrainer:
    """Treina e avalia modelos de matching"""
    
    def __init__(self):
        self.models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            'logistic_regression': LogisticRegression(
                random_state=42,
                max_iter=1000
            )
        }
        
        self.best_model = None
        self.best_model_name = None
        self.scaler = StandardScaler()
        self.feature_names = None
    
    def train_and_evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Treina múltiplos modelos e seleciona o melhor"""
        
        logger.info("Iniciando treinamento dos modelos...")
        
        # Salvar nomes das features
        self.feature_names = list(X.columns)
        
        # Tratar valores NaN
        X_clean = X.fillna(0)
        
        # Split treino/teste
        X_train, X_test, y_train, y_test = train_test_split(
            X_clean, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Escalar features para logistic regression
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        results = {}
        best_score = 0
        
        for model_name, model in self.models.items():
            logger.info(f"Treinando {model_name}...")
            
            try:
                # Usar dados escalados apenas para logistic regression
                if model_name == 'logistic_regression':
                    X_train_model = X_train_scaled
                    X_test_model = X_test_scaled
                else:
                    X_train_model = X_train
                    X_test_model = X_test
                
                # Treinar modelo
                model.fit(X_train_model, y_train)
                
                # Avaliar modelo
                train_score = model.score(X_train_model, y_train)
                test_score = model.score(X_test_model, y_test)
                
                # Cross-validation
                if model_name == 'logistic_regression':
                    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
                else:
                    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
                
                # Predições para métricas detalhadas
                if model_name == 'logistic_regression':
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # Calcular AUC
                auc_score = roc_auc_score(y_test, y_pred_proba)
                
                # Armazenar resultados
                results[model_name] = {
                    'train_score': train_score,
                    'test_score': test_score,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'auc_score': auc_score,
                    'classification_report': classification_report(y_test, y_pred),
                    'confusion_matrix': confusion_matrix(y_test, y_pred)
                }
                
                # Verificar se é o melhor modelo
                if auc_score > best_score:
                    best_score = auc_score
                    self.best_model = model
                    self.best_model_name = model_name
                
                logger.info(f"{model_name} - AUC: {auc_score:.3f}, CV: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
                
            except Exception as e:
                logger.error(f"Erro no treinamento de {model_name}: {str(e)}")
                results[model_name] = {'error': str(e)}
        
        logger.info(f"Melhor modelo: {self.best_model_name} (AUC: {best_score:.3f})")
        
        return results
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Retorna importância das features do melhor modelo"""
        
        if self.best_model is None:
            return pd.DataFrame()
        
        if hasattr(self.best_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance_df
        
        return pd.DataFrame()
    
    def save_model(self, filepath: str = "data/models/matching_model.joblib"):
        """Salva o melhor modelo treinado"""
        
        if self.best_model is None:
            logger.error("Nenhum modelo treinado para salvar")
            return
        
        # Criar diretório se não existir
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Salvar modelo e metadados
        model_package = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'trained_at': datetime.now().isoformat()
        }
        
        joblib.dump(model_package, filepath)
        logger.info(f"Modelo salvo em: {filepath}")
    
    def load_model(self, filepath: str = "data/models/matching_model.joblib"):
        """Carrega modelo salvo"""
        
        try:
            model_package = joblib.load(filepath)
            
            self.best_model = model_package['model']
            self.best_model_name = model_package['model_name']
            self.scaler = model_package['scaler']
            self.feature_names = model_package['feature_names']
            
            logger.info(f"Modelo carregado: {self.best_model_name}")
            
        except Exception as e:
            logger.error(f"Erro ao carregar modelo: {str(e)}")


def main():
    """Função principal para treinar o modelo"""
    
    # Construir dataset
    dataset_builder = MatchingDatasetBuilder()
    X, y = dataset_builder.build_training_dataset(sample_size=5000)  # Amostra para teste
    
    # Treinar modelos
    trainer = MatchingModelTrainer()
    results = trainer.train_and_evaluate(X, y)
    
    # Mostrar resultados
    print("\n=== RESULTADOS DO TREINAMENTO ===")
    for model_name, metrics in results.items():
        if 'error' in metrics:
            print(f"\n{model_name}: ERRO - {metrics['error']}")
        else:
            print(f"\n{model_name}:")
            print(f"  AUC Score: {metrics['auc_score']:.3f}")
            print(f"  Test Score: {metrics['test_score']:.3f}")
            print(f"  CV Score: {metrics['cv_mean']:.3f} (+/- {metrics['cv_std']*2:.3f})")
    
    # Mostrar importância das features
    feature_importance = trainer.get_feature_importance()
    if not feature_importance.empty:
        print(f"\n=== TOP 10 FEATURES MAIS IMPORTANTES ===")
        print(feature_importance.head(10).to_string(index=False))
    
    # Salvar modelo
    trainer.save_model()
    
    print(f"\nModelo treinado e salvo com sucesso!")


if __name__ == "__main__":
    main()