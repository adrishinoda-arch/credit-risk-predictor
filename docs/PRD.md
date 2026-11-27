# PRD — CreditRisk Predictor

**Versão:** 1.0 (Fase 8 - Concluído)
**Última atualização:** 27/11/2026
**Status:** Concluído e validado

📌 **[Clique aqui para acessar o README principal do projeto](../README.md)**, onde estão documentados os resultados, a arquitetura e o guia de execução.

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
- Relatório executivo em Jupyter Notebook.

**Fora do escopo:**
- Modelo causal (não inferimos o "efeito" de aprovar).
- Generalização para produtos além dos listados na base.
- Retreinamento automático em produção (não há ambiente produtivo).

## 4. Premissas Financeiras e Veredito (Validado)
- **Falso Negativo (FN):** Aprovar um mau pagador. Custo = perda do valor principal (`loan_amnt`).
- **Falso Positivo (FP):** Negar crédito a um bom pagador. Custo = perda da receita de juros esperada.
- **Resultado:** O modelo escolhido foi o **Random Forest (max_depth=10)**.
- **Calibração:** O Threshold ótimo encontrado foi de **0.25** (abaixo do padrão de 0.50), provando que o banco precisa ser mais rigoroso para evitar calotes (Falsos Negativos). O custo financeiro foi minimizado com essa configuração.

## 5. Requisitos Técnicos e Decisões de Projeto
- **Algoritmos:** Regressão Logística (baseline estável) e Random Forest (alta performance, vencedor).
- **Split:** 80/20 estratificado (`stratify=y`), garantindo a mesma proporção de inadimplentes.
- **Anti-Leakage:** Toda imputação, padronização e balanceamento (SMOTE) ocorreu **exclusivamente** no conjunto de treino, dentro de um `ImbPipeline`.
- **Feature Redundante:** A coluna `loan_percent_income` foi removida do modelo por ser redundante (correlação 0.998) com a nova feature `comprometimento_renda`.

## 6. Critérios de Aceitação (Checklist)
- [x] API responde a `GET /health` e `POST /predict` validados via Pydantic.
- [x] ROC-AUC da Random Forest atingiu 0.932 (Superou a meta de 0.70).
- [x] Recall da Random Forest atingiu 0.746 (Superou a meta de 0.60).
- [x] README, dicionário de dados e Model Card completos e reprodutíveis.
- [x] Versionamento via Git Flow (branches por fase e Pull Requests).

## 7. Riscos e Limitações (Model Card)
- **Viés de Seleção:** A base contém apenas empréstimos aprovados no passado. O modelo aprendeu o comportamento desse grupo filtrado.
- **Qualidade do Dado:** `person_income` é autodeclarada e pode conter ruído.
- **Data Drift:** O modelo não captura mudanças macroeconômicas (ex: crise) por não haver variável temporal.
- **Uso Restrito:** O modelo é uma ferramenta de apoio e não substitui a análise humana de crédito.