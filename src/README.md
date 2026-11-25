# CreditRisk Predictor — Predição de Inadimplência com Machine Learning

## 📌 Contexto de Negócio
Uma instituição financeira precisa decidir se aprova ou nega um empréstimo. A decisão atual é manual ou baseada em regras simples, sem estimativa quantificada de risco. O objetivo é apoiar essa decisão com uma estimativa de probabilidade de inadimplência (`loan_status = 1`).

O custo dos erros é assimétrico: um **Falso Negativo (FN)** — classificar um mau pagador como seguro — custa o principal emprestado (perda total). Um **Falso Positivo (FP)** — negar crédito a um bom pagador — custa a receita de juros esperada. O modelo final buscará minimizar a perda financeira esperada, não apenas métricas estatísticas.

## 🎯 Objetivo
**Objetivo estatístico:** estimar a probabilidade calibrada de inadimplência com bom poder discriminativo (ROC-AUC) e boa calibração (Brier Score).
**Objetivo de negócio:** definir o ponto de corte (threshold) ótimo que minimize a perda financeira do banco, considerando a matriz de custos de FP e FN.

## 📊 Dados
A base de dados utilizada é pública (Credit Risk Dataset), contendo **32.581 registros** e 12 variáveis que descrevem o perfil do solicitante (`person_income`, `person_age`), características do empréstimo (`loan_amnt`, `loan_int_rate`, `loan_grade`) e histórico de crédito. O dicionário de dados completo pode ser consultado em `docs/DATA_DICTIONARY.md`.
@'
# Dicionário de Dados — Credit Risk Dataset

Abaixo estão descritas as variáveis originais da base e a nova variável criada durante a etapa de Feature Engineering.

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
| `loan_percent_income` | Numérico | Razão entre empréstimo e renda (loan_amnt / person_income). | **Removida** do modelo (redundância perfeita com a nova feature). |
| `cb_person_default_on_file` | Categórico | Histórico de inadimplência registrado (Y/N). | Utilizado como feature. |
| `cb_person_cred_hist_length` | Numérico | Tempo de histórico de crédito (anos). | Utilizado como feature. |
| `comprometimento_renda` | Numérico | **Nova Feature**: `(loan_amnt / person_income) * 100`. | Percentual da renda comprometida. Criada em `src/features.py`. |
'@ | Set-Content -Path "docs\DATA_DICTIONARY.md" -Encoding UTF8
Write-Host "Dicionário criado com sucesso!" -ForegroundColor Green

## 🔍 Principais Descobertas da EDA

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

## ⚙️ Metodologia

### Limpeza e Tratamento de Dados (Fase 2)
Foram removidas 165 duplicatas exatas. Em seguida, foram excluídos registros com inconsistências biológicas (idades acima de 100 anos e tempo de emprego superior a 60 anos), garantindo a integridade lógica dos dados. Para os dados ausentes em `loan_int_rate` (9,56%) e `person_emp_length` (2,75%), optou-se pela imputação pela **mediana**, dada a assimetria das distribuições e a presença de outliers, evitando distorções que a média causaria.

*(Nota técnica: A imputação e o balanceamento finais serão encapsulados dentro do pipeline do Scikit-Learn na Fase 4. Isso garante que as estatísticas de treino não vazem para os dados de teste, zerando o Data Leakage.)*

*(Em construção: Detalhes de Feature Engineering, Split e Modelagem)*

## 🏆 Veredito e Decisão Financeira
*(A preencher na Fase 6)*

## 🛡️ Model Card e Limitações
*(A preencher na Fase 6)*

## 🚀 Como Executar

### Requisitos
- Python 3.14+
- Git

### Instalação do Ambiente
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