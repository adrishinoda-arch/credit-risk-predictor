"""Script de Limpeza e Tratamento de Dados (Fase 2).

Remove duplicatas e erros biológicos. A imputação de nulos será feita
exclusivamente pelo Pipeline (Fase 4) para evitar Data Leakage.
"""
import pandas as pd
from pathlib import Path
import sys

sys.path.append('.')
from src.config import DATA_PATH

def clean_data():
    print("Iniciando Fase 2: Limpeza estrutural...")
    df = pd.read_csv(DATA_PATH)
    print(f"Shape original: {df.shape}")
    
    # 1. Remover duplicatas
    df = df.drop_duplicates()
    print(f"Shape após remover duplicatas: {df.shape}")
    
    # 2. Tratar Outliers/Inválidos (Erros biológicos)
    df = df[(df['person_age'] <= 100) & (df['person_emp_length'] <= 60)]
    print(f"Shape após remover erros biológicos: {df.shape}")
    
    # 3. Salvar base processada (Nota: os nulos permanecem aqui de propósito!)
    processed_path = Path("data/processed/credit_risk_clean.csv")
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    print(f"Base limpa salva em {processed_path}")
    print("Nota: Dados ausentes em loan_int_rate e person_emp_length mantidos para o Pipeline.")

if __name__ == "__main__":
    clean_data()