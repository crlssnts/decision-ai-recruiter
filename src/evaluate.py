"""
Módulo de avaliação COMPLETA de modelos para Decision AI Recruiter
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, precision_recall_curve, f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import logging
from typing import Dict, Any, Tuple

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Classe para avaliação completa de modelos"""
    
    def __init__(self, model_path: str):
        self.model_package = joblib.load(model_path)
        self.model = self.model_package['model']
        self.model_name = self.model_package.get('model_name', 'unknown')
        self.scaler = self.model_package.get('scaler', None)
        self.feature_names = self.model_package.get('feature_names', [])
        
    def evaluate_comprehensive(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Avaliação completa do modelo"""
        
        # Preparar dados
        X_test_clean = X_test.fillna(0)
        
        # Aplicar scaling se necessário
        if self.scaler and 'logistic' in self.model_name:
            X_test_processed = self.scaler.transform(X_test_clean)
        else:
            X_test_processed = X_test_clean
        
        # Predições
        y_pred = self.model.predict(X_test_processed)
        y_pred_proba = self.model.predict_proba(X_test_processed)[:, 1]
        
        # Métricas principais
        auc_score = roc_auc_score(y_test, y_pred_proba)
        f1 = f1_score(y_test, y_pred)
        
        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        # Confusion matrix
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        # Feature importance (se disponível)
        feature_importance = self._get_feature_importance()
        
        results = {
            'auc_score': auc_score,
            'f1_score': f1,
            'accuracy': class_report['accuracy'],
            'precision': class_report['weighted avg']['precision'],
            'recall': class_report['weighted avg']['recall'],
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'feature_importance': feature_importance,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        return results
    
    def _get_feature_importance(self) -> pd.DataFrame:
        """Extrai importância das features"""
        if hasattr(self.model, 'feature_importances_'):
            return pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
        return pd.DataFrame()
    
    def generate_evaluation_report(self, results: Dict[str, Any]) -> str:
        """Gera relatório de avaliação"""
        
        report = f"""
=== RELATÓRIO DE AVALIAÇÃO - {self.model_name.upper()} ===

MÉTRICAS PRINCIPAIS:
- AUC Score: {results['auc_score']:.3f}
- F1 Score: {results['f1_score']:.3f}
- Accuracy: {results['accuracy']:.3f}
- Precision: {results['precision']:.3f}
- Recall: {results['recall']:.3f}

MATRIZ DE CONFUSÃO:
{results['confusion_matrix']}

TOP 10 FEATURES MAIS IMPORTANTES:
"""
        
        if not results['feature_importance'].empty:
            for _, row in results['feature_importance'].head(10).iterrows():
                report += f"- {row['feature']}: {row['importance']:.3f}\n"
        
        return report

def evaluate_model(model_path: str, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """Função principal de avaliação"""
    evaluator = ModelEvaluator(model_path)
    results = evaluator.evaluate_comprehensive(X_test, y_test)
    
    # Print resultados
    report = evaluator.generate_evaluation_report(results)
    print(report)
    
    return results

if __name__ == "__main__":
    print("Módulo de avaliação completo carregado")