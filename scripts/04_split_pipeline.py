"""Script da Fase 4: Split Estratificado e Validação do Pipeline Anti-Leakage."""
import sys
from pathlib import Path

# Adiciona a pasta raiz do projeto ao PATH do Python para encontrar o 'src'
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from src.pipeline import build_pipeline
from src.config import RANDOM_STATE, TEST_SIZE, TARGET

def run_split():
    print("Iniciando Fase 4: Split Estratificado e Pipeline...")
    
    # 1. Carregar base com a feature criada (Fase 3)
    df = pd.read_csv("data/processed/credit_risk_features.csv")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    
    # 2. Split 80/20 ANTES de qualquer transformação estatística
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    
    print(f"Treino: {X_train.shape[0]} amostras | Teste: {X_test.shape[0]} amostras")
    print(f"Proporção de inadimplentes no treino: {y_train.mean():.4f}")
    print(f"Proporção de inadimplentes no teste:  {y_test.mean():.4f}")
    
    # 3. Testar a construção do Pipeline com um modelo simples
    print("\nConstruindo Pipeline (Imputer -> Scaler -> OHE -> SMOTE -> LogReg)...")
    modelo = LogisticRegression(random_state=RANDOM_STATE)
    pipe = build_pipeline(modelo, use_smote=True)
    
    # O Fit aplica as transformações e o SMOTE APENAS no treino
    print("Aplicando fit no treino...")
    pipe.fit(X_train, y_train)
    
    # O Predict desativa o SMOTE e usa apenas os parâmetros aprendidos no treino
    print("Avaliando no teste (sem SMOTE)...")
    score = pipe.score(X_test, y_test)
    print(f"Acurácia base no teste: {score:.4f}")
    print("Pipeline construído e validado sem Data Leakage.")

if __name__ == "__main__":
    run_split()