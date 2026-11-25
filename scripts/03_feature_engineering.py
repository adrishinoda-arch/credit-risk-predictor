"""Script da Fase 3: Feature Engineering.

Aplica a criação da variável 'comprometimento_renda' de forma
reutilizável (via src/features.py) e salva a base atualizada.
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.append('.')
from src.features import add_comprometimento_renda

def run_feature_engineering():
    print("Iniciando Fase 3: Feature Engineering...")
    
    # Lê a base limpa e sem nulos da Fase 2
    input_path = Path("data/processed/credit_risk_clean.csv")
    df = pd.read_csv(input_path)
    
    # Aplica a função do src/features.py
    df = add_comprometimento_renda(df)
    
    print(f"Shape após adicionar a feature: {df.shape}")
    
    # Salva a base com a feature (mas ainda sem imputação/balanceamento)
    output_path = Path("data/processed/credit_risk_features.csv")
    df.to_csv(output_path, index=False)
    print(f"Base com features salva em {output_path}")

if __name__ == "__main__":
    run_feature_engineering()