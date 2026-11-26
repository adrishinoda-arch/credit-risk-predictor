"""API REST para disponibilização do modelo de risco de crédito."""
import sys
from pathlib import Path
from contextlib import asynccontextmanager

# Adiciona a raiz ao PATH para importar o src
sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from app.schemas import PredictRequest, PredictResponse
from src.features import add_comprometimento_renda

# Dicionário global para armazenar o modelo em memória
ml_model = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega o modelo na inicialização da API e limpa na finalização."""
    caminho_modelo = Path("models/credit_risk_model.joblib")
    if not caminho_modelo.exists():
        raise RuntimeError(f"Modelo não encontrado em {caminho_modelo}. Rode a Fase 6 primeiro.")
    
    print("Carregando artefato de Machine Learning...")
    artefato = joblib.load(caminho_modelo)
    ml_model["pipeline"] = artefato["modelo"]
    ml_model["threshold"] = artefato["threshold"]
    print(f"Modelo carregado: {artefato['nome_modelo']} | Threshold: {artefato['threshold']}")
    yield
    ml_model.clear()

app = FastAPI(
    title="CreditRisk Predictor API",
    description="API para predição de inadimplência com decisão financeira.",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health")
def health_check():
    """Verifica se a API está online e o modelo carregado."""
    if "pipeline" not in ml_model:
        raise HTTPException(status_code=503, detail="Modelo não carregado.")
    return {"status": "ok", "modelo_pronto": True}

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Recebe os dados do cliente e retorna a probabilidade de inadimplência e a ação."""
    try:
        # 1. Transforma o Pydantic em um DataFrame (formato que o modelo espera)
        dados = request.model_dump()
        df = pd.DataFrame([dados])
        
        # 2. Aplica a Feature Engineering reutilizável
        df = add_comprometimento_renda(df)
        
        # 3. Realiza a predição de probabilidade
        prob = ml_model["pipeline"].predict_proba(df)[0][1]
        threshold = ml_model["threshold"]
        
        # 4. Regras de Negócio para classificação e recomendação
        if prob < 0.15:
            risco = "BAIXO"
            acao = "APROVAR"
        elif prob < threshold:
            risco = "MEDIO"
            acao = "ANALISE_MANUAL"
        else:
            risco = "ALTO"
            acao = "NEGAR"
            
        return PredictResponse(
            probabilidade_inadimplencia=round(float(prob), 4),
            classificacao_risco=risco,
            acao_recomendada=acao,
            threshold_aplicado=float(threshold)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))