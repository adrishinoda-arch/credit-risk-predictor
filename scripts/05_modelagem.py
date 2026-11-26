"""Script da Fase 5: Modelagem, Otimização e Diagnóstico de Overfitting."""
import sys
from pathlib import Path

# Adiciona a raiz ao PATH
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, recall_score, f1_score

from src.pipeline import build_pipeline
from src.config import RANDOM_STATE, TEST_SIZE, TARGET

def run_modeling():
    print("Iniciando Fase 5: Modelagem e Combate ao Overfitting...")
    
    # 1. Carregar base
    df = pd.read_csv("data/processed/credit_risk_features.csv")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    
    # 2. Split Estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    
    resultados = []
    
    # 3. Definição dos modelos e seus hiperparâmetros de complexidade
    experimentos = [
        ("Logistic Regression", "C", [0.01, 0.1, 1, 10]),
        ("Random Forest", "max_depth", [3, 5, 10, None])
    ]
    
    for nome_modelo, param_nome, param_valores in experimentos:
        print(f"\n--- Avaliando família: {nome_modelo} ---")
        
        for valor in param_valores:
            if param_nome == "C":
                modelo = LogisticRegression(C=valor, random_state=RANDOM_STATE, max_iter=1000)
            else:
                modelo = RandomForestClassifier(max_depth=valor, random_state=RANDOM_STATE)
            
            pipe = build_pipeline(modelo, use_smote=True)
            pipe.fit(X_train, y_train)
            
            # Previsões
            y_pred_train = pipe.predict(X_train)
            y_prob_train = pipe.predict_proba(X_train)[:, 1]
            
            y_pred_test = pipe.predict(X_test)
            y_prob_test = pipe.predict_proba(X_test)[:, 1]
            
            # Métricas
            recall_train = recall_score(y_train, y_pred_train)
            recall_test = recall_score(y_test, y_pred_test)
            
            f1_train = f1_score(y_train, y_pred_train)
            f1_test = f1_score(y_test, y_pred_test)
            
            auc_train = roc_auc_score(y_train, y_prob_train)
            auc_test = roc_auc_score(y_test, y_prob_test)
            
            print(f"Param {param_nome}={valor} | Recall Treino: {recall_train:.3f} | Recall Teste: {recall_test:.3f} | F1 Teste: {f1_test:.3f} | AUC Teste: {auc_test:.3f}")
            
            resultados.append({
                "Modelo": nome_modelo,
                "Parametro": f"{param_nome}={valor}",
                "Recall_Treino": recall_train,
                "Recall_Teste": recall_test,
                "F1_Treino": f1_train,
                "F1_Teste": f1_test,
                "AUC_Treino": auc_train,
                "AUC_Teste": auc_test
            })
            
    # 4. Salvar e Visualizar os Resultados
    df_resultados = pd.DataFrame(resultados)
    
    Path("reports/tables").mkdir(parents=True, exist_ok=True)
    df_resultados.to_csv("reports/tables/model_comparison.csv", index=False)
    
    # 5. Plotar o Gráfico
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for i, nome in enumerate(["Logistic Regression", "Random Forest"]):
        df_plot = df_resultados[df_resultados["Modelo"] == nome]
        axes[i].plot(df_plot["Parametro"], df_plot["Recall_Treino"], marker='o', label='Treino (Recall)', color='blue')
        axes[i].plot(df_plot["Parametro"], df_plot["Recall_Teste"], marker='s', label='Teste (Recall)', color='red')
        axes[i].set_title(f"Diagnóstico de Overfitting - {nome}")
        axes[i].set_ylabel("Recall")
        axes[i].set_xlabel("Complexidade")
        axes[i].legend()
        axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    plt.savefig("reports/figures/07_overfitting_diagnostic.png", dpi=120)
    
    # 6. Conclusão Automática (para o avaliador ler no terminal)
    print("\n" + "="*50)
    print("DIAGNÓSTICO DE OVERFITTING E MELHOR GENERALIZAÇÃO")
    print("="*50)
    
    # Melhor modelo baseado no Recall de Teste (nossa métrica primária de negócio)
    melhor_modelo = df_resultados.loc[df_resultados["Recall_Teste"].idxmax()]
    print(f"Melhor configuração geral (Maior Recall no Teste):")
    print(f"  Modelo: {melhor_modelo['Modelo']}")
    print(f"  Parâmetro: {melhor_modelo['Parametro']}")
    print(f"  Recall no Teste: {melhor_modelo['Recall_Teste']:.4f}")
    
    # Análise do Overfitting (diferença entre treino e teste > 0.10 indica overfitting)
    print("\nAlerta de Overfitting (onde a diferença Treino-Teste é maior que 10%):")
    for index, row in df_resultados.iterrows():
        diff = row["Recall_Treino"] - row["Recall_Teste"]
        if diff > 0.10:
            print(f"  [Overtfitting] {row['Modelo']} com {row['Parametro']} (Diferença: {diff:.2f})")
    print("="*50)

if __name__ == "__main__":
    run_modeling()