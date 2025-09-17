"""
Rotas da API Decision AI Recruiter
"""

from fastapi import APIRouter, HTTPException, Depends
from typing import List
import logging

from .main import (
    MatchRequest, MatchResponse, 
    CandidateRankingRequest, CandidateRankingResponse,
    predict_match, rank_candidates, get_model
)

logger = logging.getLogger(__name__)

# Router para organizar endpoints
router = APIRouter()

@router.post("/predict", response_model=MatchResponse)
async def predict_endpoint(request: MatchRequest, model: dict = Depends(get_model)):
    """Endpoint para predição de match"""
    return await predict_match(request, model)

@router.post("/rank-candidates", response_model=CandidateRankingResponse)
async def rank_endpoint(request: CandidateRankingRequest, model: dict = Depends(get_model)):
    """Endpoint para ranking de candidatos"""
    return await rank_candidates(request, model)

@router.get("/status")
async def status():
    """Status da API"""
    return {"status": "operational", "version": "1.0.0"}