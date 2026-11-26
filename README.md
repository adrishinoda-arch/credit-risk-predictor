# CreditRisk Predictor — Predição de Inadimplência com Machine Learning

## Sumário
- [1. Contexto de Negócio](#1-contexto-de-negócio)
- [2. Objetivo](#2-objetivo)
- [3. Dados e Dicionário](#3-dados-e-dicionário)
- [4. Principais Descobertas da EDA](#4-principais-descobertas-da-eda)
- [5. Metodologia](#5-metodologia)
- [6. Veredito e Decisão Financeira](#6-veredito-e-decisão-financeira)
- [7. Model Card e Limitações](#7-model-card-e-limitações)
- [8. Como Executar](#8-como-executar)
- [9. Estrutura do Projeto](#9-estrutura-do-projeto)
- [10. Licença](#10-licença)

---

## 1. Contexto de Negócio

Uma instituição financeira precisa decidir se aprova ou nega um empréstimo. A decisão atual é manual ou baseada em regras simples, sem estimativa quantificada de risco. O objetivo é apoiar essa decisão com uma estimativa de probabilidade de inadimplência (`loan_status = 1`).

O custo dos erros é assimétrico: um **Falso Negativo (FN)** — classificar um mau pagador como seguro — custa o principal emprestado (perda total). Um **Falso Positivo (FP)** — negar crédito a um bom pagador — custa a receita de juros esperada. O modelo final buscará minimizar a perda financeira esperada, não apenas métricas estatísticas.

📌 **[Acesse o PRD (Product Requirements Document)](docs/PRD.md)** para ver as premissas financeiras, escopo detalhado e critérios de aceitação da solução.

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 2. Objetivo

**Objetivo estatístico:** estimar a probabilidade calibrada de inadimplência com bom poder discriminativo (ROC-AUC) e boa calibração (Brier Score).

**Objetivo de negócio:** definir o ponto de corte (threshold) ótimo que minimize a perda financeira do banco, considerando a matriz de custos de FP e FN.

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 3. Dados e Dicionário

A base de dados utilizada é pública (Credit Risk Dataset), contendo **32.581 registros** e 12 variáveis originais. Abaixo está o dicionário de dados completo, incluindo a nova feature de engenharia (`comprometimento_renda`) criada para este projeto:

| Nome da Coluna | Tipo | Descrição | Tratamento / Observação |
| :--- | :--- | :--- | :--- |
| `person_age` | Numérico | Idade do solicitante (anos). | Removidos registros > 100 (erros biológicos). |
| `person_income` | Numérico | Renda anual declarada. | Nenhum nulo encontrado. |
| `person_home_ownership` | Categórico | Tipo de moradia (RENT, OWN, MORTGAGE, OTHER). | Utilizado como feature. |
| `person_emp_length` | Numérico | Tempo de emprego atual (anos). | Imputado com a mediana. Outliers > 60 removidos. |
| `loan_intent` | Categórico | Motivo do empréstimo (EDUCATION, MEDICAL, VENTURE, etc). | Utilizado como feature. |
| `loan_grade` | Categórico | Grade de risco do empréstimo (A a G). | A representa o menor risco. |
| `loan_amnt` | Numérico | Valor total do empréstimo solicitado. | Utilizado como feature. |
| `loan_int_rate` | Numérico | Taxa de juros do empréstimo. | Imputado com a mediana (9,56% de nulos). |
| `loan_status` | Numérico | **Variável Alvo**. 1 = Inadimplente, 0 = Adimplente. | Desbalanceamento: 22% positivos. |
| `loan_percent_income` | Numérico | Razão entre empréstimo e renda (loan_amnt / person_income). | **Removida** do modelo (redundância com a nova feature). |
| `cb_person_default_on_file` | Categórico | Histórico de inadimplência registrado (Y/N). | Utilizado como feature. |
| `cb_person_cred_hist_length` | Numérico | Tempo de histórico de crédito (anos). | Utilizado como feature. |
| `comprometimento_renda` | Numérico | **Nova Feature**: `(loan_amnt / person_income) * 100`. | Percentual da renda comprometida. Criada em `src/features.py`. |

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 4. Principais Descobertas da EDA

A análise exploratória revelou que a variável-alvo (`loan_status`) apresenta um **desbalanceamento de aproximadamente 78% (adimplentes) contra 22% (inadimplentes)**. Isso indica que a acurácia não é uma métrica adequada, exigindo o uso de técnicas de balanceamento (ex: SMOTE) durante o treinamento.

<p align="center">
  <img src="reports/figures/01_target_distribution.png" alt="Distribuição da variável alvo" width="500"/>
</p>

Foram identificados dados ausentes em apenas duas variáveis: `loan_int_rate` (9,56%) e `person_emp_length` (2,75%). A análise de distribuições (histogramas) confirmou a assimetria dessas variáveis, justificando a imputação pela **mediana**. A base também apresentou **165 duplicatas exatas** e valores biologicamente impossíveis (ex: `person_age > 100`), que foram devidamente tratados.

A matriz de correlação apontou que as variáveis mais associadas ao risco de inadimplência são `loan_int_rate` (0,34) e `loan_percent_income` (0,38). Contudo, comprovou-se empiricamente que `loan_percent_income` é redundante com a nova feature `comprometimento_renda` (correlação de 0,998), e por isso será removida para evitar multicolinearidade. Identificou-se também alta correlação entre `person_age` e `cb_person_cred_hist_length` (0,86).

<p align="center">
  <img src="reports/figures/04_correlation_heatmap.png" alt="Matriz de Correlação" width="600"/>
</p>

O comportamento das variáveis faz sentido para o domínio de crédito. Como esperado, a taxa de inadimplência cresce conforme a grade do empréstimo piora (de A para G), confirmando que o risco já é parcialmente precificado na concessão do crédito:

<p align="center">
  <img src="reports/figures/05_risk_by_grade.png" alt="Taxa de risco por grade" width="500"/>
</p>

Por fim, ao analisarmos a nova feature `comprometimento_renda`, observamos que clientes inadimplentes (linha vermelha) concentram-se em faixas de comprometimento de renda mais altas quando comparados aos adimplentes (linha verde), validando o poder preditivo desta variável criada:

<p align="center">
  <img src="reports/figures/06_feature_vs_target.png" alt="Distribuição da feature por classe" width="500"/>
</p>

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 5. Metodologia

### 5.1 Limpeza e Tratamento de Dados
Para garantir a integridade do modelo, a base de dados passou por um rigoroso processo de limpeza. Inicialmente, removemos 165 registros duplicados para evitar que o modelo criasse um viés de repetição. Em seguida, eliminamos 894 registros com inconsistências biológicas (como idades superiores a 100 anos ou tempo de emprego irreais), que claramente se tratavam de erros de preenchimento. A base final ficou com 31.522 clientes.

Um ponto de atenção fundamental foi o tratamento de dados ausentes (nulos). Para evitar o temido **Data Leakage** (vazamento de dados), nós **não preenchemos os nulos nesta etapa**. A imputação pela mediana ocorrerá exclusivamente dentro do pipeline de treinamento, garantindo que o modelo aprenda as estatísticas apenas com os dados de treino e nunca "espie" os dados de teste.

### 5.2 Jornada do Dado (Data Lineage)
A tabela abaixo resume a evolução da base de dados ao longo do projeto, desde a extração bruta até a entrada no modelo. Ela serve como um registro de governança e rastreabilidade.

| Etapa | Volume (Linhas x Colunas) | O que foi feito? | Impacto para o Negócio |
| :--- | :--- | :--- | :--- |
| **1. Dados Brutos** | 32.581 x 12 | Extração original do Kaggle. | Base inicial com 22% de inadimplentes. |
| **2. Exploração (EDA)** | 32.581 x 12 | Diagnóstico de nulos, duplicatas, outliers e correlações. | Mapeamento dos riscos e entendimento do perfil do cliente. |
| **3. Data Prep** | **31.522 x 12** | Remoção de duplicatas e erros biológicos (idades impossíveis). | Dados mais limpos, sem vieses de repetição ou digitação. |
| **4. Feature Engineering** | 31.522 x 13 | Criação da feature `comprometimento_renda`. | Adição de uma variável de negócio com alto poder preditivo. |
| **5. Pipeline (Treino/Teste)** | 25.217 (Treino)<br>6.305 (Teste) | Divisão 80/20, imputação, codificação, escalonamento e SMOTE. | Prevenção total de vazamento de dados (Zero Data Leakage) e tratamento do desbalanceamento. |
| **6. Modelagem** | 25.217 / 6.305 | Treinamento de 8 configurações (Logística e Random Forest). | Escolha dos 2 melhores modelos (um estável e um de alta performance). |
| **7. Produção (API)** | 1 x 12 (JSON) | O JSON passa pelo Pydantic, a feature `comprometimento_renda` é calculada via `src/features.py`, e os dados entram no Pipeline treinado (Imputer, Scaler, OHE). | Garantia de que o modelo em produção aplica as mesmas regras do treino (Zero Training-Serving Skew), retornando a probabilidade e a ação de crédito. |

### 5.3 Modelagem e Combate ao Overfitting
Para garantir a melhor generalização, comparamos duas famílias de algoritmos: **Regressão Logística** (linear) e **Random Forest** (não-linear baseado em árvores). Variamos 4 hiperparâmetros de complexidade para cada modelo, sempre avaliando as métricas simultaneamente no Treino e no Teste (foco em Recall e ROC-AUC).

A tabela abaixo demonstra o comportamento dos 8 experimentos realizados (os vencedores de cada família estão em **negrito**):

| Modelo | Parâmetro | Recall (Treino) | Recall (Teste) | F1-Score (Teste) | ROC-AUC (Teste) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Regressão Logística | C=0.01 | 0.779 | 0.780 | 0.647 | 0.876 |
| Regressão Logística | C=0.1 | 0.780 | 0.785 | 0.653 | 0.876 |
| **Regressão Logística** | **C=1** | **0.778** | **0.786** | **0.654** | **0.876** |
| Regressão Logística | C=10 | 0.778 | 0.784 | 0.654 | 0.876 |
| Random Forest | max_depth=3 | 0.730 | 0.734 | 0.689 | 0.891 |
| Random Forest | max_depth=5 | 0.753 | 0.753 | 0.738 | 0.909 |
| **Random Forest** | **max_depth=10** | **0.769** | **0.746** | **0.806** | **0.932** |
| Random Forest | max_depth=None | 1.000 | 0.742 | 0.823 | 0.933 |

**Diagnóstico de Overfitting:**
Observa-se claramente o fenômeno de overfitting na Random Forest sem limite de profundidade (`max_depth=None`). O modelo "decorou" 100% dos dados de treino (Recall 1.000), mas apresentou uma queda acentuada ao generalizar para o teste (Recall 0.742). A Regressão Logística, por sua vez, mostrou-se altamente estável (Treino ≈ Teste), mas com teto de performance inferior.

**Modelos Selecionados para a Decisão Financeira:**
1. **Regressão Logística (C=1):** Selecionada pelo maior Recall no teste (78,6%), sendo a melhor para não deixar passar maus pagadores.
2. **Random Forest (max_depth=10):** Selecionada pelo alto poder discriminativo (ROC-AUC de 93,2% e F1-Score de 80,6%), equilibrando performance e um leve sinal de overfitting.

<p align="center">
  <img src="reports/figures/07_overfitting_diagnostic.png" alt="Diagnóstico de Overfitting: Treino vs Teste" width="800"/>
</p>

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 6. Veredito e Decisão Financeira

A etapa de avaliação financeira traduz as métricas estatísticas em impacto real no caixa do banco. Para isso, analisamos os custos de cada erro:
- **Falso Negativo (FN):** Aprovar um mau pagador. O banco perde o valor principal do empréstimo (`loan_amnt`). *Custo Alto*.
- **Falso Positivo (FP):** Negar crédito a um bom pagador. O banco perde apenas a receita de juros esperada (`loan_amnt * loan_int_rate`). *Custo Baixo*.

### 6.1 Matrizes de Confusão (Threshold Padrão = 0.50)
Abaixo, comparamos o comportamento dos dois melhores modelos selecionados na fase anterior, avaliando o threshold padrão de 50%:

<p align="center">
  <img src="reports/figures/08_confusion_matrix_Logistic.png" alt="Matriz de Confusão - Regressão Logística" width="45%"/>
  <img src="reports/figures/08_confusion_matrix_Random.png" alt="Matriz de Confusão - Random Forest" width="45%"/>
</p>

A Random Forest apresentou um F1-Score de 0.81 (contra 0.65 da Logística), mostrando-se muito superior em evitar alarmes falsos (Precision de 88%) sem perder a capacidade de detectar os inadimplentes (Recall de 75%).

### 6.2 Otimização de Threshold (Calibração Econômica)
Como o custo do Falso Negativo é muito maior para o banco, um modelo "paranóico" é financeiramente melhor do que um modelo "permissivo". Para encontrar o ponto de equilíbrio, simulamos o prejuízo financeiro total para diversos pontos de corte (de 0.10 a 0.90).

O gráfico abaixo mostra que o custo cai drasticamente até atingir o **threshold ótimo de 0.25** (cerca de 25% de probabilidade), ponto a partir do qual o banco começa a perder dinheiro negando crédito para bons clientes.

<p align="center">
  <img src="reports/figures/09_custo_vs_threshold_Random.png" alt="Custo Financeiro vs Threshold" width="700"/>
</p>

**Veredito Final:** O modelo campeão é a **Random Forest (max_depth=10)** operando com um **Threshold de 0.25**. Com essa configuração, o modelo consegue a melhor generalização estatística e o menor custo financeiro esperado (evitando prejuízos milionários com calotes). O pipeline e o threshold foram serializados juntos no arquivo `models/credit_risk_model.joblib` para uso em produção.

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 7. Model Card e Limitações
*(A preencher na Fase 6)*

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 8. Como Executar

### 8.1 Requisitos
- Python 3.14+
- Git

### 8.2 Instalação do Ambiente
```bash
# Clone o repositório
git clone https://github.com/SEU_USUARIO/credit-risk-predictor.git
cd credit-risk-predictor

# Crie e ative o ambiente virtual
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

# Instale as dependências
pip install -r requirements.txt
```
### 8.3 Reproduzir o Projeto
Para executar as etapas de análise, limpeza, feature engineering, modelagem e avaliação financeira:
```bash
python scripts/01_eda.py
python scripts/01c_graficos_extra.py
python scripts/02_limpeza.py
python scripts/03_feature_engineering.py
python scripts/04_split_pipeline.py
python scripts/05_modelagem.py
python scripts/06_avaliacao_financeira.py
```

### 8.4 Rodar a API (FastAPI)

Com o ambiente ativado e as dependências instaladas, inicie o servidor local:
```bash
python -m uvicorn app.main:app --reload
```
A API estará disponível em http://127.0.0.1:8000.

Documentação Interativa (Swagger UI): Acesse http://127.0.0.1:8000/docs para testar os endpoints.

Endpoints Disponíveis:
GET /health: Verifica a saúde da API e se o modelo está carregado.

POST /predict: Recebe os dados do cliente e retorna a probabilidade de inadimplência, a classificação de risco e a ação recomendada.

Exemplo de Payload (JSON):

```bash
{
  "person_age": 24,
  "person_income": 60000,
  "person_home_ownership": "RENT",
  "person_emp_length": 4.0,
  "loan_intent": "EDUCATION",
  "loan_grade": "B",
  "loan_amnt": 20000,
  "loan_int_rate": 11.5,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 3
}
```

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 14. Autoria

| | |
|---|---|
| **Nome** | Adriana Shinoda |
| **LinkedIn** | [adriana-shinoda](https://www.linkedin.com/in/adriana-shinoda-8577a651) |
| **E-mail** | [adrishinoda@hotmail.com](mailto:adrishinoda@hotmail.com) |
| **GitHub** | [adrishinoda-arch](https://github.com/adrishinoda-arch) |
| **Instituição** | SENAI/SC — Programa SCTEC |
| **Ano** | 2026 |

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

