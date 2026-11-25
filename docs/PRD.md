# PRD — CreditRisk Predictor

**Versão:** 1.0 (Fase 1)
**Última atualização:** 25/11/2026
**Status:** Rascunho (Premissas Financeiras a serem calibradas na Fase 6)

## 1. Problema e Contexto
Uma instituição financeira precisa decidir se aprova ou nega um empréstimo. O processo atual não possui uma estimativa quantificada do risco de inadimplência (`loan_status = 1`). O objetivo é apoiar essa decisão com uma probabilidade calibrada, minimizando o prejuízo financeiro.

## 2. Objetivo e Métricas de Sucesso
- **Objetivo Estatístico:** Estimar a probabilidade calibrada de inadimplência com bom poder discriminativo (ROC-AUC) e boa calibração (Brier Score).
- **Objetivo de Negócio:** Definir o ponto de corte (threshold) ótimo que minimize a perda financeira esperada.
- **Métricas de Sucesso:** O modelo vencedor não será o de maior Acurácia ou F1, mas sim o que apresentar a menor **Perda Financeira Esperada** na simulação de custos.

## 3. Escopo
**Dentro do escopo:**
- Classificação binária (Regressão Logística e Random Forest).
- Comparação de estratégias de balanceamento (`SMOTE` vs `class_weight`).
- Análise de threshold financeiro.
- API REST local (FastAPI) para inferência.

**Fora do escopo:**
- Modelo causal (não inferimos o "efeito" de aprovar).
- Generalização para produtos além dos listados na base.
- Retreinamento automático em produção (não há ambiente produtivo).

## 4. Premissas Financeiras (Rascunho)
- **Falso Negativo (FN):** Aprovar um mau pagador. Custo = perda do valor principal (`loan_amnt`).
- **Falso Positivo (FP):** Negar crédito a um bom pagador. Custo = perda da receita de juros esperada.
- *Nota: A razão exata entre FN e FP será calibrada na Fase 6 com base na distribuição real das taxas de juros da base.*

## 5. Requisitos Técnicos e Decisões de Projeto
- **Algoritmos:** Regressão Logística (modelo linear interpretável) e Random Forest (modelo não linear, robusto a outliers).
- **Split:** 80/20 estratificado (`stratify=y`), garantindo a mesma proporção de inadimplentes.
- **Anti-Leakage:** Toda imputação, padronização e balanceamento (SMOTE) deve ocorrer **exclusivamente** no conjunto de treino, dentro de um pipeline do Scikit-Learn/Imbalanced-Learn.
- **Feature Redundante:** A coluna `loan_percent_income` será removida do modelo por ser redundante (correlação 0.998) com a nova feature `comprometimento_renda`.

## 6. Critérios de Aceitação da Solução
1. API responde a `GET /health` e `POST /predict` (retornando probabilidade, risco e ação recomendada).
2. O modelo atinge ROC-AUC ≥ 0,70 e Recall ≥ 0,60 no conjunto de teste.
3. README e dicionário de dados completos e reprodutíveis.

## 7. Riscos e Limitações
- **Viés de Seleção:** A base contém apenas empréstimos aprovados no passado. O modelo aprenderá o comportamento desse grupo filtrado.
- **Qualidade do Dado:** `person_income` é autodeclarada e pode conter ruído.
- **Data Drift:** O modelo não captura mudanças macroeconômicas (ex: crise), por não haver variável temporal.