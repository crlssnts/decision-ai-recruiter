"""
Monitoramento de drift do modelo Decision AI Recruiter
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging
import json

logger = logging.getLogger(__name__)

class ModelDriftDetector:
    """Detecta drift nos dados de entrada do modelo"""
    
    def __init__(self):
        self.baseline_stats = {}
        self.alerts = []
    
    def set_baseline(self, X_baseline: pd.DataFrame):
        """Define estatísticas baseline para comparação"""
        self.baseline_stats = {
            'means': X_baseline.mean().to_dict(),
            'stds': X_baseline.std().to_dict(),
            'timestamp': datetime.now().isoformat()
        }
        logger.info("Baseline de drift definido")
    
    def detect_drift(self, X_new: pd.DataFrame, threshold: float = 2.0):
        """Detecta drift comparando com baseline"""
        if not self.baseline_stats:
            logger.warning("Baseline não definido")
            return False
        
        drift_detected = False
        current_stats = X_new.mean()
        
        for feature in current_stats.index:
            if feature in self.baseline_stats['means']:
                baseline_mean = self.baseline_stats['means'][feature]
                baseline_std = self.baseline_stats['stds'][feature]
                current_mean = current_stats[feature]
                
                if abs(current_mean - baseline_mean) > threshold * baseline_std:
                    drift_detected = True
                    alert = {
                        'feature': feature,
                        'baseline_mean': baseline_mean,
                        'current_mean': current_mean,
                        'threshold_exceeded': abs(current_mean - baseline_mean) / baseline_std,
                        'timestamp': datetime.now().isoformat()
                    }
                    self.alerts.append(alert)
                    logger.warning(f"Drift detectado em {feature}")
        
        return drift_detected