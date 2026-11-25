import pandas as pd
import sys

sys.path.append('.')
from src.config import DATA_PATH
from src.features import add_comprometimento_renda

def check_redundancia():
    print("Verificando redundância da feature...")
    df = pd.read_csv(DATA_PATH)
    df_feat = add_comprometimento_renda(df)
    
    corr = df_feat[["comprometimento_renda", "loan_percent_income"]].corr().iloc[0, 1]
    diff = (df_feat["comprometimento_renda"] - df_feat["loan_percent_income"] * 100).abs()
    
    print("-" * 40)
    print(f"Correlação: {corr:.6f}")
    print(f"Diferença máxima absoluta: {diff.max():.10f}")
    print(f"Diferença mediana: {diff.median():.10f}")
    print(f"Registros com diferença > 0.01: {(diff > 0.01).sum()} de {len(diff)}")
    print("-" * 40)

if __name__ == "__main__":
    check_redundancia()
