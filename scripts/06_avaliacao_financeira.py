"""Script da Fase 6: Avaliação Financeira, Threshold e Serialização."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from src.pipeline import build_pipeline
from src.config import RANDOM_STATE, TEST_SIZE, TARGET

def run_financial_evaluation():
    print("Iniciando Fase 6: Avaliação Financeira e Veredito...")
    
    # 1. Carregar dados e recriar o split
    df = pd.read_csv("data/processed/credit_risk_features.csv")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    
    # 2. Definir os 2 modelos campeões da Fase 5
    modelos_campeoes = {
        "Logistic Regression (C=1)": LogisticRegression(C=1, random_state=RANDOM_STATE, max_iter=1000),
        "Random Forest (max_depth=10)": RandomForestClassifier(max_depth=10, random_state=RANDOM_STATE)
    }
    
    # 3. Calcular custos financeiros (com proteção contra valores nulos)
    # Preenche os nulos apenas para o cálculo do custo, usando a mediana do treino
    mediana_taxa = X_train['loan_int_rate'].median()
    taxa_teste_preenchida = X_test['loan_int_rate'].fillna(mediana_taxa).values
    
    custo_fn = X_test['loan_amnt'].values
    custo_fp = X_test['loan_amnt'].values * (taxa_teste_preenchida / 100)
    
    resultados_financeiros = {}
    
    for nome, modelo in modelos_campeoes.items():
        print(f"\n--- Avaliando Financeiramente: {nome} ---")
        
        # Treinar o Pipeline
        pipe = build_pipeline(modelo, use_smote=True)
        pipe.fit(X_train, y_train)
        
        # Obter as probabilidades no teste
        y_probs = pipe.predict_proba(X_test)[:, 1]
        
        # Gerar Relatório e Matriz de Confusão no threshold padrão (0.50)
        y_pred_50 = (y_probs >= 0.50).astype(int)
        
        print("\nClassification Report (Threshold = 0.50):")
        print(classification_report(y_test, y_pred_50))
        
        # Plotar Matriz de Confusão
        cm = confusion_matrix(y_test, y_pred_50)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Adimplente', 'Inadimplente'])
        disp.plot(cmap='Blues')
        plt.title(f"Matriz de Confusão - {nome} (Threshold 0.50)")
        plt.savefig(f"reports/figures/08_confusion_matrix_{nome.split()[0]}.png", dpi=120)
        plt.close()
        
        # 4. Avaliar impacto do Threshold (de 0.1 a 0.9)
        thresholds = np.arange(0.1, 0.95, 0.05)
        custos_totais = []
        
        for t in thresholds:
            y_pred = (y_probs >= t).astype(int)
            
            # Falsos Positivos (FP): previu 1, mas era 0
            fps = ((y_pred == 1) & (y_test == 0)).sum()
            # Falsos Negativos (FN): previu 0, mas era 1
            fns = ((y_pred == 0) & (y_test == 1)).sum()
            
            # Custo Total = (Qtd FN * Custo Médio FN) + (Qtd FP * Custo Médio FP)
            # Para simplificar, usamos a média dos custos da base de teste
            custo_total = (fns * custo_fn.mean()) + (fps * custo_fp.mean())
            custos_totais.append(custo_total)
            
        resultados_financeiros[nome] = {
            "pipeline": pipe,
            "thresholds": thresholds,
            "custos": custos_totais,
            "melhor_threshold": thresholds[np.argmin(custos_totais)],
            "menor_custo": min(custos_totais),
            "y_probs": y_probs
        }
        
        # Plotar Custo vs Threshold
        plt.figure(figsize=(8, 5))
        plt.plot(thresholds, custos_totais, marker='o', color='purple')
        plt.axvline(x=resultados_financeiros[nome]["melhor_threshold"], color='red', linestyle='--', label='Threshold Ótimo')
        plt.title(f"Custo Financeiro vs Threshold - {nome}")
        plt.xlabel("Threshold (Ponto de Corte)")
        plt.ylabel("Custo Total Esperado (R$)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(f"reports/figures/09_custo_vs_threshold_{nome.split()[0]}.png", dpi=120)
        plt.close()
        
    # 5. Veredito e Serialização
    print("\n" + "="*50)
    print("VEREDITO DE NEGÓCIO E SERIALIZAÇÃO")
    print("="*50)
    
    # Escolher o modelo com o menor custo geral
    melhor_modelo_nome = min(resultados_financeiros, key=lambda k: resultados_financeiros[k]["menor_custo"])
    dados_melhor = resultados_financeiros[melhor_modelo_nome]
    
    print(f"Modelo Vencedor: {melhor_modelo_nome}")
    print(f"Threshold Ótimo: {dados_melhor['melhor_threshold']:.2f}")
    print(f"Menor Custo Esperado no Teste: R$ {dados_melhor['menor_custo']:,.2f}")
    
    # 6. Salvar o Pipeline + Threshold usando Joblib
    Path("models").mkdir(parents=True, exist_ok=True)
    artefato_final = {
        "modelo": dados_melhor["pipeline"],
        "threshold": dados_melhor["melhor_threshold"],
        "nome_modelo": melhor_modelo_nome,
        "features_esperadas": list(X_train.columns)
    }
    
    caminho_artefato = "models/credit_risk_model.joblib"
    joblib.dump(artefato_final, caminho_artefato)
    print(f"Artefato salvo com sucesso em: {caminho_artefato}")

if __name__ == "__main__":
    run_financial_evaluation()