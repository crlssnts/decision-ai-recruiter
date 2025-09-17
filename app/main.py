"""
API FastAPI para o Decision AI Recruiter
Serve o modelo de matching candidato-vaga treinado
"""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
from contextlib import asynccontextmanager
import joblib
import pandas as pd
from datetime import datetime
import logging

# Usar caminho relativo mais robusto
import os
import sys
from pathlib import Path

# Adicionar src ao path de forma mais robusta
project_root = Path(__file__).parent.parent
src_path = str(project_root / "src")
sys.path.insert(0, src_path)

# Importar módulos com tratamento de erro
try:
    from feature_engineering import CombinedFeatureEngineer
    from preprocessing import ApplicantProcessor, JobProcessor
    logger = logging.getLogger(__name__)
    logger.info("Módulos importados com sucesso")
except ImportError as e:
    logger = logging.getLogger(__name__)
    logger.error(f"Erro de import: {e}")
    logger.info(f"Tentando importar de: {src_path}")
    # Definir classes mock se necessário
    class CombinedFeatureEngineer:
        def create_all_features(self, *args, **kwargs):
            return {}
    class ApplicantProcessor:
        pass
    class JobProcessor:
        pass

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Variáveis globais para modelo e componentes
model_package = None
feature_engineer = None

def load_model():
    """Carrega o modelo treinado e componentes necessários"""
    global model_package, feature_engineer
    
    try:
        model_path = "data/models/improved_matching_model.joblib"
        if not os.path.exists(model_path):
            # Fallback para modelo original se melhorado não existir
            model_path = "data/models/matching_model.joblib"
        
        model_package = joblib.load(model_path)
        feature_engineer = CombinedFeatureEngineer()
        
        logger.info(f"Modelo carregado: {model_package.get('model_name', 'unknown')}")
        logger.info(f"Versão: {model_package.get('version', 'v1')}")
        logger.info(f"Treinado em: {model_package.get('trained_at', 'unknown')}")
        
    except Exception as e:
        logger.error(f"Erro ao carregar modelo: {str(e)}")
        raise

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Iniciando Decision AI Recruiter API...")
    load_model()
    logger.info("API pronta para uso!")
    yield
    # Shutdown (se necessário)
    logger.info("Encerrando API...")

# Inicializar FastAPI com lifespan
app = FastAPI(
    title="Decision AI Recruiter API",
    description="API para matching inteligente entre candidatos e vagas usando Machine Learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modelos Pydantic para request/response
class CandidateData(BaseModel):
    name: str = Field(..., description="Nome do candidato")
    email: str = Field(..., description="Email do candidato")
    cv_text: str = Field(..., description="Texto do CV em português")
    skills: List[str] = Field(default=[], description="Lista de skills do candidato")
    experience_years: int = Field(default=0, description="Anos de experiência")
    location: str = Field(..., description="Localização do candidato")
    education_level: str = Field(default="", description="Nível de educação")
    previous_roles: List[str] = Field(default=[], description="Cargos anteriores")
    technical_knowledge: str = Field(default="", description="Conhecimentos técnicos")
    professional_level: str = Field(default="", description="Nível profissional (Junior/Pleno/Senior)")
    salary_expectation: str = Field(default="", description="Expectativa salarial")
    city: str = Field(default="", description="Cidade")
    state: str = Field(default="", description="Estado")
    phone: str = Field(default="", description="Telefone")

class JobData(BaseModel):
    job_title: str = Field(..., description="Título da vaga")
    client: str = Field(..., description="Cliente/Empresa")
    main_activities: str = Field(..., description="Principais atividades da vaga")
    technical_behavioral_skills: str = Field(..., description="Skills técnicas e comportamentais requeridas")
    required_skills: List[str] = Field(default=[], description="Skills obrigatórias")
    min_experience: int = Field(default=0, description="Experiência mínima em anos")
    location: str = Field(..., description="Localização da vaga")
    job_level: str = Field(default="", description="Nível da vaga")
    professional_level: str = Field(default="", description="Nível profissional requerido")
    city: str = Field(default="", description="Cidade da vaga")
    state: str = Field(default="", description="Estado da vaga")
    contract_type: str = Field(default="", description="Tipo de contratação")
    education_level: str = Field(default="", description="Nível de educação requerido")
    english_level: str = Field(default="", description="Nível de inglês requerido")

class MatchRequest(BaseModel):
    candidate: CandidateData
    job: JobData
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Contexto adicional")

class MatchResponse(BaseModel):
    match_score: float = Field(..., description="Score de compatibilidade (0-1)")
    probability_success: float = Field(..., description="Probabilidade de sucesso da contratação")
    confidence: float = Field(..., description="Confiança da predição")
    features_breakdown: Dict[str, float] = Field(..., description="Breakdown das features principais")
    recommendation: str = Field(..., description="Recomendação (HIGH_MATCH/MEDIUM_MATCH/LOW_MATCH)")
    processing_time_ms: float = Field(..., description="Tempo de processamento em milissegundos")

class CandidateRankingRequest(BaseModel):
    candidates: List[CandidateData]
    job: JobData
    top_k: int = Field(default=5, ge=1, le=20, description="Número de candidatos no ranking")

class RankedCandidate(BaseModel):
    candidate: CandidateData
    match_score: float
    probability_success: float
    rank: int

class CandidateRankingResponse(BaseModel):
    job_title: str
    ranked_candidates: List[RankedCandidate]
    total_candidates: int
    processing_time_ms: float

def get_model():
    """Dependency para garantir que o modelo está carregado"""
    if model_package is None:
        raise HTTPException(status_code=500, detail="Modelo não carregado")
    return model_package

@app.get("/")
async def root():
    """Endpoint raiz com informações da API"""
    return {
        "message": "Decision AI Recruiter API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model_package is not None,
        "endpoints": ["/docs", "/predict", "/predict/batch", "/rank-candidates", "/health"]
    }

@app.get("/health")
async def health_check():
    """Health check robusto com métricas do sistema"""
    import psutil
    import os
    
    # Status básico
    status = "healthy"
    issues = []
    
    # Verificar modelo
    model_status = model_package is not None
    if not model_status:
        status = "degraded"
        issues.append("model_not_loaded")
    
    # Métricas de sistema
    try:
        memory_percent = psutil.virtual_memory().percent
        cpu_percent = psutil.cpu_percent(interval=0.1)
        disk_usage = psutil.disk_usage('/').percent
        
        # Alertas de recursos
        if memory_percent > 85:
            issues.append("high_memory_usage")
        if cpu_percent > 80:
            issues.append("high_cpu_usage")
        if disk_usage > 90:
            issues.append("high_disk_usage")
            
    except ImportError:
        # Se psutil não disponível, usar valores básicos
        memory_percent = cpu_percent = disk_usage = None
        issues.append("system_metrics_unavailable")
    
    # Determinar status final
    if issues:
        status = "degraded"
    
    return {
        "status": status,
        "timestamp": datetime.now().isoformat(),
        "model": {
            "loaded": model_status,
            "name": model_package.get('model_name', 'unknown') if model_package else None,
            "version": model_package.get('version', 'v1') if model_package else None,
            "trained_at": model_package.get('trained_at', 'unknown') if model_package else None
        },
        "system": {
            "memory_usage_percent": memory_percent,
            "cpu_usage_percent": cpu_percent,
            "disk_usage_percent": disk_usage
        },
        "issues": issues,
        "uptime_seconds": (datetime.now() - datetime.fromisoformat("2025-09-17T18:00:00")).total_seconds()
    }

@app.post("/predict", response_model=MatchResponse)
async def predict_match(request: MatchRequest, model: dict = Depends(get_model)):
    """
    Prediz compatibilidade entre um candidato e uma vaga
    """
    start_time = datetime.now()
    
    try:
        # Converter dados de entrada para formato interno
        candidate_data = {
            'name': request.candidate.name,
            'email': request.candidate.email,
            'cv_text': request.candidate.cv_text,
            'skills': request.candidate.skills,
            'experience_years': request.candidate.experience_years,
            'location': request.candidate.location,
            'education_level': request.candidate.education_level,
            'previous_roles': request.candidate.previous_roles,
            'technical_knowledge': request.candidate.technical_knowledge,
            'professional_level': request.candidate.professional_level,
            'salary_expectation': request.candidate.salary_expectation,
            'city': request.candidate.city,
            'state': request.candidate.state,
            'phone': request.candidate.phone
        }
        
        job_data = {
            'job_title': request.job.job_title,
            'client': request.job.client,
            'main_activities': request.job.main_activities,
            'technical_behavioral_skills': request.job.technical_behavioral_skills,
            'required_skills': request.job.required_skills,
            'min_experience': request.job.min_experience,
            'location': request.job.location,
            'job_level': request.job.job_level,
            'professional_level': request.job.professional_level,
            'city': request.job.city,
            'state': request.job.state,
            'contract_type': request.job.contract_type,
            'education_level': request.job.education_level,
            'english_level': request.job.english_level
        }
        
        # Criar features usando o feature engineer
        features = feature_engineer.create_all_features(
            candidate_data,
            job_data,
            request.context
        )
        
        # Adicionar features temporais simuladas (para compatibilidade com modelo)
        enhanced_features = _add_simulated_temporal_features(features, request.context)
        
        # Preparar dados para predição
        feature_names = model['feature_names']
        X = pd.DataFrame([enhanced_features])
        
        # Garantir que todas as features necessárias estão presentes
        for feature in feature_names:
            if feature not in X.columns:
                X[feature] = 0
        
        # Reordenar colunas para match com modelo
        X = X[feature_names].fillna(0)
        
        # Fazer predição
        if 'logistic' in model['model_name']:
            X_scaled = model['scaler'].transform(X)
            probability = model['model'].predict_proba(X_scaled)[0]
        else:
            probability = model['model'].predict_proba(X)[0]
        
        # Extrair resultados
        probability_success = float(probability[1])
        match_score = enhanced_features.get('overall_compatibility_score', probability_success)
        
        # Calcular confiança baseada na diferença entre probabilidades
        confidence = float(abs(probability[1] - probability[0]))
        
        # Determinar recomendação usando match_score
        if match_score >= 0.75:
            recommendation = "HIGH_MATCH"
        elif match_score >= 0.50:
            recommendation = "MEDIUM_MATCH"
        else:
            recommendation = "LOW_MATCH"
        
        # Features breakdown
        features_breakdown = {
            'skill_compatibility': enhanced_features.get('skill_match_score', 0),
            'text_similarity': enhanced_features.get('text_similarity_score', 0),
            'location_compatibility': enhanced_features.get('location_compatibility_score', 0),
            'experience_compatibility': enhanced_features.get('experience_level_compatibility', 0),
            'overall_score': match_score
        }
        
        # Calcular tempo de processamento
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return MatchResponse(
            match_score=float(match_score),
            probability_success=probability_success,
            confidence=confidence,
            features_breakdown=features_breakdown,
            recommendation=recommendation,
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Erro na predição: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro na predição: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(requests: List[MatchRequest], model: dict = Depends(get_model)):
    """
    Prediz compatibilidade para múltiplos pares candidato-vaga
    """
    results = []
    
    for i, request in enumerate(requests):
        try:
            result = await predict_match(request, model)
            results.append({"index": i, "result": result, "error": None})
        except Exception as e:
            results.append({"index": i, "result": None, "error": str(e)})
    
    return {
        "results": results,
        "total_requests": len(requests),
        "successful_predictions": len([r for r in results if r["error"] is None])
    }

@app.post("/rank-candidates", response_model=CandidateRankingResponse)
async def rank_candidates(request: CandidateRankingRequest, model: dict = Depends(get_model)):
    """
    Rankeia candidatos para uma vaga específica
    """
    start_time = datetime.now()
    
    try:
        ranked_candidates = []
        
        # Calcular score para cada candidato
        for candidate in request.candidates:
            match_request = MatchRequest(candidate=candidate, job=request.job)
            match_result = await predict_match(match_request, model)
            
            ranked_candidates.append({
                'candidate': candidate,
                'match_score': match_result.match_score,
                'probability_success': match_result.probability_success
            })
        
        # Ordenar por probabilidade de sucesso
        ranked_candidates.sort(key=lambda x: x['probability_success'], reverse=True)
        
        # Pegar top K e adicionar rank
        top_candidates = []
        for i, candidate_data in enumerate(ranked_candidates[:request.top_k]):
            top_candidates.append(RankedCandidate(
                candidate=candidate_data['candidate'],
                match_score=candidate_data['match_score'],
                probability_success=candidate_data['probability_success'],
                rank=i + 1
            ))
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return CandidateRankingResponse(
            job_title=request.job.job_title,
            ranked_candidates=top_candidates,
            total_candidates=len(request.candidates),
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Erro no ranking: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erro no ranking: {str(e)}")

def _add_simulated_temporal_features(features: Dict, context: Dict) -> Dict:
    """Adiciona features temporais simuladas para compatibilidade com modelo"""
    enhanced = features.copy()
    
    # Simular features que o modelo espera
    enhanced.update({
        'comment_length': len(str(context.get('comment', ''))),
        'days_to_update': context.get('days_to_update', 5),
        'month_applied': datetime.now().month,
        'is_urgent_hire': 0,
        'recruiter_encoded': hash(context.get('recruiter', 'default')) % 100,
        'job_type_encoded': 2
    })
    
    return enhanced

# Middleware para logging de requests
@app.middleware("http")
async def log_requests(request, call_next):
    start_time = datetime.now()
    response = await call_next(request)
    process_time = (datetime.now() - start_time).total_seconds()
    
    logger.info(f"{request.method} {request.url.path} - {response.status_code} - {process_time:.3f}s")
    
    return response

# Importar drift detection
try:
    sys.path.insert(0, str(project_root / "monitoring"))
    from drift_detection import ModelDriftDetector
    drift_detector = ModelDriftDetector()
except ImportError:
    drift_detector = None

@app.get("/monitoring/status")
async def monitoring_status():
    """Endpoint básico de monitoramento"""
    if drift_detector is None:
        return {"status": "monitoring_unavailable", "reason": "drift_detection_not_loaded"}
    
    return {
        "status": "monitoring_active", 
        "baseline_configured": bool(drift_detector.baseline_stats),
        "alerts_count": len(drift_detector.alerts),
        "last_check": datetime.now().isoformat()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)