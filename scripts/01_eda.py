import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.append('.')
from src.config import DATA_PATH, TARGET

REPORTS = Path("reports")
(REPORTS / "tables").mkdir(parents=True, exist_ok=True)
(REPORTS / "figures").mkdir(parents=True, exist_ok=True)

def run_eda():
    print("Carregando dados...")
    df = pd.read_csv(DATA_PATH)
    print(f"Shape: {df.shape}")
    
    print("Salvando tabelas...")
    df.describe(include="all").T.to_csv(REPORTS / "tables/describe.csv")
    
    nulos = pd.DataFrame({
        "nulos": df.isnull().sum(),
        "pct": (df.isnull().mean() * 100).round(2),
    }).sort_values("nulos", ascending=False)
    nulos.to_csv(REPORTS / "tables/nulos.csv")
    print(f"Duplicatas exatas: {df.duplicated().sum()}")
    
    dist = df[TARGET].value_counts(normalize=True).rename("proporcao").to_frame()
    dist["contagem"] = df[TARGET].value_counts()
    dist.to_csv(REPORTS / "tables/target_distribution.csv")
    
    num_cols = ["person_age", "person_income", "person_emp_length",
                "loan_amnt", "loan_int_rate", "loan_percent_income",
                "cb_person_cred_hist_length"]
    
    df[num_cols + [TARGET]].corr().to_csv(REPORTS / "tables/correlacoes.csv")
    
    print("Gerando figuras...")
    sns.set_theme(style="whitegrid")
    
    # Fig 1: target
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET, ax=ax)
    ax.set_title(f"Distribuição de {TARGET}")
    plt.tight_layout()
    plt.savefig(REPORTS / "figures/01_target_distribution.png", dpi=120)
    plt.close()
    
    # Fig 2: distribuições
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.histplot(df[col].dropna(), bins=50, kde=True, ax=axes[i])
        axes[i].set_title(col)
    for j in range(len(num_cols), len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(REPORTS / "figures/02_numeric_distributions.png", dpi=120)
    plt.close()
    
    # Fig 3: outliers
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.boxplot(data=df, y=col, ax=axes[i])
        axes[i].set_title(col)
    for j in range(len(num_cols), len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(REPORTS / "figures/03_outliers_boxplots.png", dpi=120)
    plt.close()
    
    # Fig 4: heatmap
    corr = df[num_cols + [TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Matriz de correlação")
    plt.tight_layout()
    plt.savefig(REPORTS / "figures/04_correlation_heatmap.png", dpi=120)
    plt.close()
    
    print("OK — EDA concluída e artefatos salvos em reports/")

if __name__ == "__main__":
    run_eda()
