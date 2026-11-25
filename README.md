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

## 2. Objetivo

**Objetivo estatístico:** estimar a probabilidade calibrada de inadimplência com bom poder discriminativo (ROC-AUC) e boa calibração (Brier Score).

**Objetivo de negócio:** definir o ponto de corte (threshold) ótimo que minimize a perda financeira do banco, considerando a matriz de custos de FP e FN.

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

## 5. Metodologia

### 5.1 Limpeza e Tratamento de Dados
A etapa de limpeza estrutural foi conduzida no script `02_limpeza.py`. Foram removidas **165 duplicatas exatas**, garantindo que o modelo não atribua peso indevido a clientes repetidos na base. 

Em seguida, foram excluídos **894 registros** com inconsistências biológicas (idades acima de 100 anos e tempo de emprego superior a 60 anos), por se tratarem de erros de digitação que gerariam padrões falsos de aprendizado. A base resultante ficou com **31.522 registros**.

*(Nota técnica de Anti-Leakage: Os dados ausentes em `loan_int_rate` (9,56%) e `person_emp_length` (2,75%) foram intencionalmente **mantidos** neste arquivo. A imputação pela mediana será realizada exclusivamente pelo Pipeline do Scikit-Learn na Fase 4, garantindo que as estatísticas de treino não vazem para o conjunto de teste).*

### 5.2 Jornada do Dado (Data Lineage)
A tabela abaixo registra a evolução da base de dados, as transformações aplicadas em cada etapa e o impacto no volume de dados.

| Etapa | Volume (Linhas x Colunas) | Transformações Aplicadas | Justificativa / Impacto |
| :--- | :--- | :--- | :--- |
| **1. Dados Brutos (Raw)** | 32.581 x 12 | Nenhuma. Dados originais extraídos do Kaggle. | Ponto de partida. Base com 22% de inadimplentes. |
| **2. Análise Exploratória (EDA)** | 32.581 x 12 | Identificação de nulos (9,56% e 2,75%), 165 duplicatas e outliers biológicos. | Decisões mapeadas, mas nenhuma linha foi alterada ainda. |
| **3. Data Prep (Limpeza)** | **31.522 x 12** | `drop_duplicates()` e filtro de idades > 100 / tempo de emprego > 60. | Remoção de vieses e erros de digitação. **Nulos mantidos** para evitar vazamento no pipeline. |
| **4. Pipeline (Treino)** | *(A preencher na Fase 4)* | Imputação (mediana), OneHotEncoder, StandardScaler e SMOTE. | Transformações ocorrem **apenas no treino** para garantir Zero Data Leakage. |
| **5. Dados de Produção** | *(A preencher na Fase 7)* | Requisições da API (JSON) passam pelo mesmo pipeline. | Garantia de que o modelo em produção vê os dados como no treino. |

## 6. Veredito e Decisão Financeira
*(A preencher na Fase 6)*

## 7. Model Card e Limitações
*(A preencher na Fase 6)*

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