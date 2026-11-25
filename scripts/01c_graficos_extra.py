import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import numpy as np

sys.path.append('.')
from src.config import DATA_PATH, TARGET
from src.features import add_comprometimento_renda

REPORTS = Path("reports/figures")

def plot_extra():
    df = pd.read_csv(DATA_PATH)
    df = add_comprometimento_renda(df)
    
    sns.set_theme(style="whitegrid")
    
    # --- Gráfico 5: Taxa de inadimplência por loan_grade ---
    fig, ax = plt.subplots(figsize=(8, 5))
    # Calcula a média de inadimplência (como loan_status é 0 e 1, a média é a taxa)
    taxa_risco = df.groupby('loan_grade')[TARGET].mean().reset_index()
    sns.barplot(data=taxa_risco, x='loan_grade', y=TARGET, palette='Reds', ax=ax)
    ax.set_title('Taxa de Inadimplência por Grade do Empréstimo')
    ax.set_ylabel('Probabilidade de Inadimplência (%)')
    ax.set_xlabel('Grade do Empréstimo (A = Melhor, G = Pior)')
    
    # Formata o eixo y como porcentagem
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:.0%}".format(x)))
    plt.tight_layout()
    plt.savefig(REPORTS / "05_risk_by_grade.png", dpi=120)
    plt.close()
    
    # --- Gráfico 6: Distribuição da nova feature por classe ---
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.kdeplot(data=df, x='comprometimento_renda', hue=TARGET, fill=True, common_norm=False, palette=['green', 'red'], alpha=0.5, ax=ax)
    ax.set_title('Distribuição do Comprometimento de Renda por Status')
    ax.set_xlabel('Comprometimento de Renda (%)')
    ax.set_ylabel('Densidade')
    ax.set_xlim(0, 100) # Limita o eixo X para focar na massa de dados (exclui outliers extremos)
    plt.tight_layout()
    plt.savefig(REPORTS / "06_feature_vs_target.png", dpi=120)
    plt.close()

    print("Gráficos extras gerados com sucesso em reports/figures/!")

if __name__ == "__main__":
    plot_extra()
