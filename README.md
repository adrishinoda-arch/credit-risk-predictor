<a id="topo"></a>

# CreditRisk Predictor — Predição de Inadimplência com Machine Learning

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![Pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)

</div>

> **Resumo Executivo:** Pipeline ponta a ponta de Machine Learning para predição de inadimplência de crédito. Através do tratamento anti-leakage e otimização financeira, o modelo campeão (Random Forest com threshold ajustado para 0.25) atinge um ROC-AUC de 0.932 e é disponibilizado via API REST com FastAPI, minimizando o prejuízo do banco com calotes.

---

## Sumário

- [1. Contexto de Negócio](#1-contexto-de-negócio)
- [2. Objetivo](#2-objetivo)
- [3. Dados e Dicionário](#3-dados-e-dicionário)
- [4. Principais Descobertas da EDA](#4-principais-descobertas-da-eda)
- [5. Metodologia](#5-metodologia)
- [6. Versionamento e Fluxo de Trabalho](#6-versionamento-e-fluxo-de-trabalho-git-workflow)
- [7. Veredito e Decisão Financeira](#7-veredito-e-decisão-financeira)
- [8. Registros de Decisão de Arquitetura (ADRs)](#8-registros-de-decisão-de-arquitetura-adrs)
- [9. Model Card e Limitações](#9-model-card-e-limitações)
- [10. Como Executar](#10-como-executar)
- [11. Estrutura do Projeto](#11-estrutura-do-projeto)
- [12. Licença](#12-licença)
- [13. Segurança da Informação e LGPD](#13-segurança-da-informação-e-lgpd)
- [14. Autoria](#14-autoria)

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

A escolha de remoção em vez de clipping foi feita pois, embora a Random Forest seja robusta a outliers, a Regressão Logística (um dos modelos) é sensível a distorções em distâncias e escalas, o que poderia prejudicar seu desempenho.

### 5.2 Jornada do Dado (Data Lineage)
A tabela abaixo documenta a linhagem e a evolução da base de dados, desde a extração bruta até o consumo em produção. Este registro de governança garante a rastreabilidade de cada transformação aplicada e comprova a ausência de vazamento de dados (Data Leakage).

| Etapa | Volume (Linhas x Colunas) | O que foi feito? | Impacto para o Negócio |
| :--- | :--- | :--- | :--- |
| **1. Dados Brutos (Raw)** | 32.581 x 12 | Extração original do Kaggle. | Base inicial com 22% de inadimplentes. |
| **2. Exploração (EDA)** | 32.581 x 12 | Diagnóstico de nulos, duplicatas, outliers e correlações. | Mapeamento dos riscos e entendimento do perfil do cliente. |
| **3. Data Prep** | **31.522 x 12** | Remoção de duplicatas e inconsistências biológicas (ex: idades > 100 anos). | Dados mais limpos, mitigando vieses de repetição e erros de digitação. |
| **4. Feature Engineering** | 31.522 x 13 | Criação da feature `comprometimento_renda` e remoção da redundante `loan_percent_income`. | Adição de uma variável de negócio com alto poder preditivo e redução de multicolinearidade. |
| **5. Pipeline (Treino/Teste)** | **25.217 (Treino)**<br>6.305 (Teste) | Split estratificado 80/20, imputação (mediana), OHE, escalonamento e SMOTE (apenas no treino). | **Prevenção total de vazamento de dados** (Zero Data Leakage) e tratamento do desbalanceamento. |
| **6. Modelagem** | 25.217 / 6.305 | Treinamento de 8 configurações (Regressão Logística e Random Forest). | Escolha dos 2 melhores modelos (um estável e um de alta performance). |
| **7. Produção (API)** | **1 x 10 (JSON)** | O JSON passa pelo Pydantic, a feature é calculada em tempo real e os dados entram no Pipeline serializado. | Garantia de que a API aplica as mesmas regras do treino (**Zero Training-Serving Skew**), retornando a probabilidade e a ação de crédito. |

> **Nota do Cientista de Dados:** A rigorosa separação entre as Etapas 3 e 5 é o que garante a validade do modelo. Os dados brutos foram higienizados estruturalmente (Fase 2), mas as transformações estatísticas (imputação e escalonamento) ocorreram exclusivamente *dentro* do Pipeline do Scikit-Learn (Fase 4). Isso impede que as estatísticas do conjunto de teste "vazem" para o treinamento.

<div align="right"><a href="#indice">↑ Voltar ao índice</a></div>

### 5.3 Modelagem e Combate ao Overfitting

As variáveis categóricas foram tratadas com OneHotEncoder(handle_unknown="ignore") dentro do Pipeline. Isso garante que, se a API receber uma categoria nunca vista no treino, o modelo não quebre, apenas ignore essa informação.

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

### 5.4 Decisões de Engenharia: VSCode vs. Notebook

Para garantir que o projeto fosse  um produto de software pronto para o mercado, adotou-se uma arquitetura híbrida de desenvolvimento:

**5.4.1. O Código de Produção (VSCode e Scripts Python)**
Todo o pipeline de dados, treinamento, avaliação financeira e a API foram construídos de forma **modular em scripts Python** (pastas `src/` e `scripts/`). 
*   **Por que não foi feito tudo no notebook?** Notebooks são excelentes para exploração, mas o cenário é diferente para produção. O código em `.py` permite versionamento limpo no Git (sem metadados e outputs massivos), separação de responsabilidades, testes automatizados e, crucialmente, permite que o nosso modelo seja importado pela API (FastAPI). 

**5.4.2. O Relatório Visual (`notebooks/01_relatorio_final.ipynb`)**
O notebook foi mantido no repositório com um propósito específico: **Storytelling e Auditoria**.
*   Ele não dita a regra de negócio, mas serve como um "Relatório Executivo Interativo". Ele consolida os gráficos gerados pelos scripts, exibe o `classification_report` e demonstra a comunicação com a API rodando em tempo real. Ele foi desenhado que o entendimento da jornada analítica esteja posta sem precisar rodar um único script de terminal.

### 5.5 Arquitetura de Software: Por que separar `src/` de `scripts/`?

Para garantir que o projeto fosse modular, testável e reutilizável, adotamos a separação entre as pastas `src/` e `scripts/`. Essa decisão segue os princípios da Clean Architecture:

```text
credit-risk-predictor/
├── src/       # A "Biblioteca" (Regras de negócio e funções reutilizáveis)
└── scripts/   # Os "Executáveis" (Orquestração e fluxo do pipeline)
```

* A pasta src/ (Source): Contém os módulos de código puro (ex: features.py, pipeline.py, config.py). Ela é o "motor" do projeto. As funções aqui não executam nada sozinhas; elas são desenhadas para serem importadas.

* É o que permite que a API (app/main.py) e os scripts de treinamento importem exatamente a mesma função add_comprometimento_renda. Isso garante o Zero Training-Serving Skew (o modelo vê os dados exatamente da mesma forma no treino e em produção). Além disso, o código em src/ pode ser testado de forma unitária (Pytest).

* A pasta scripts/ (Scripts): Contém os arquivos executáveis (ex: 01_eda.py, 05_modelagem.py). Ela é a "ignição". A função desses arquivos é ler os dados brutos, chamar as funções da pasta src/, e salvar os resultados (gráficos, tabelas, modelos .joblib).

* Se necessário rodar o projeto do zero, é sabido exatamente a ordem de execução dos scripts (01 ao 06). Se uma regra de negócio mudar (ex: a fórmula do comprometimento de renda), altera-se apenas em src/features.py, e todos os scripts e a API serão atualizados automaticamente.


<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 6. Versionamento e Fluxo de Trabalho (Git Workflow)

Para garantir a segurança do código e uma evolução organizada, o projeto adotou práticas rigorosas de Engenharia de Software em vez de commits massivos direto na branch principal.

### 6.1. Estratégia de Feature Branches
A branch `main` foi mantida estritamente estável (pronta para "produção"). Todo o desenvolvimento ocorreu em branches isoladas por fase do projeto (ex: `feat/fase-1-eda`, `feat/fase-2-dataprep`, `feat/fase-4-split-pipeline`, `feat/fase-7-api`).
*   **Benefício:** Se uma etapa apresentasse um erro grave, a branch poderia ser descartada sem comprometer as entregas anteriores já validadas.

### 6.2. Pull Requests (PRs) como Mecanismo de Revisão
Ao final de cada fase, um Pull Request era aberto com uma descrição detalhada do que foi implementado e os critérios de aceitação atingidos.
*   **O "Porquê" em um projeto solo:** O PR foi utilizado como um mecanismo de **auto-revisão (Self-Review)**. Antes de integrar o código à `main`, o diff era revisado para garantir que nenhuma credencial, arquivo de dados pesado ou código morto fosse commitado.
*   **Rollback Seguro:** O PR cria um "ponto de restauração" (merge commit). Caso uma modelagem quebrasse a API nas semanas seguintes, seria possível reverter apenas o merge específico daquela feature sem afetar o restante do projeto.

### 6.3. Conventional Commits
As mensagens de commit seguiram o padrão *Conventional Commits* (`feat:`, `fix:`, `docs:`, `chore:`). Isso garante que o histórico do Git seja lido como um changelog do projeto, permitindo que qualquer avaliador ou recrutador entenda a evolução da arquitetura apenas olhando o `git log`.

<div align="right"><a href="#indice">↑ Voltar ao índice</a></div>

## 7. Veredito e Decisão Financeira

A etapa de avaliação financeira traduz as métricas estatísticas em impacto real no caixa do banco. Para isso, analisamos os custos de cada erro:
- **Falso Negativo (FN):** Aprovar um mau pagador. O banco perde o valor principal do empréstimo (`loan_amnt`). *Custo Alto*.
- **Falso Positivo (FP):** Negar crédito a um bom pagador. O banco perde apenas a receita de juros esperada (`loan_amnt * loan_int_rate`). *Custo Baixo*.

### 7.1 Matrizes de Confusão (Threshold Padrão = 0.50)
Abaixo, comparamos o comportamento dos dois melhores modelos selecionados na fase anterior, avaliando o threshold padrão de 50%:

<p align="center">
  <img src="reports/figures/08_confusion_matrix_Logistic.png" alt="Matriz de Confusão - Regressão Logística" width="45%"/>
  <img src="reports/figures/08_confusion_matrix_Random.png" alt="Matriz de Confusão - Random Forest" width="45%"/>
</p>

**Relatório de Classificação (Random Forest - Threshold 0.50):**
```text
              precision    recall  f1-score   support

           0       0.93      0.97      0.95      4943
           1       0.88      0.75      0.81      1362

    accuracy                           0.92      6305
   macro avg       0.90      0.86      0.88      6305
weighted avg       0.92      0.92      0.92      6305
```

A Random Forest apresentou um F1-Score de 0.81 (contra 0.65 da Logística), mostrando-se muito superior em evitar alarmes falsos (Precision de 88%) sem perder a capacidade de detectar os inadimplentes (Recall de 75%).

### 7.2 Otimização de Threshold (Calibração Econômica)
Como o custo do Falso Negativo é muito maior para o banco, um modelo "paranóico" é financeiramente melhor do que um modelo "permissivo". Para encontrar o ponto de equilíbrio, simulamos o prejuízo financeiro total para diversos pontos de corte (de 0.10 a 0.90).

O gráfico abaixo mostra que o custo cai drasticamente até atingir o **threshold ótimo de 0.25** (cerca de 25% de probabilidade), ponto a partir do qual o banco começa a perder dinheiro negando crédito para bons clientes.

<p align="center">
  <img src="reports/figures/09_custo_vs_threshold_Random.png" alt="Custo Financeiro vs Threshold" width="700"/>
</p>

**Veredito Final:** O modelo campeão é a **Random Forest (max_depth=10)** operando com um **Threshold de 0.25**. Com essa configuração, o modelo consegue a melhor generalização estatística e o menor custo financeiro esperado (evitando prejuízos milionários com calotes). O pipeline e o threshold foram serializados juntos no arquivo `models/credit_risk_model.joblib` para uso em produção.

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 8. Registros de Decisão de Arquitetura (ADRs)

| ID | Decisão | Contexto / Motivação | Consequências |
| :--- | :--- | :--- | :--- |
| **ADR 01** | **ImbPipeline em vez de Pipeline padrão** | O Pipeline do Scikit-Learn não gerencia nativamente o SMOTE no `.fit()` sem afetar o `.predict()`. | O `ImbPipeline` garante que o balanceamento ocorra apenas no treino, prevenindo Data Leakage na validação e na API. |
| **ADR 02** | **Otimização de Threshold** | O threshold padrão de 0.50 não reflete a assimetria de custos do banco. | Ajustar o ponto de corte para 0.25 reduziu o prejuízo esperado. O modelo prioriza não deixar passar caloteiros (Falsos Negativos). |
| **ADR 03** | **Modelo campeão: Random Forest (depth=10)** | A Regressão Logística é estável, mas limitada. O Random Forest sem poda (`depth=None`) sofreu overfitting severo. | A profundidade 10 equilibrou a alta performance (AUC 0.932) sem "decorar" o treino (Treino/Teste muito próximos). |
| **ADR 04** | **Feature Engineering fora do Pipeline** | A regra `comprometimento_renda` é aritmética (sem parâmetros aprendidos). | Criada em `src/features.py` para garantir consistência exata entre treino e inferência (Training-Serving Skew zero). |

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 9. Model Card e Limitações

### 9.1 Finalidade do Modelo
O modelo tem como objetivo estimar a probabilidade de inadimplência de um solicitante de crédito, apoiando a decisão de aprovação ou negação de empréstimos. Ele atua como uma ferramenta de triagem para reduzir a perda financeira esperada, não substituindo a análise humana.

### 9.2 População-Alvo
O modelo foi treinado com dados históricos de empréstimos aprovados. A população representa clientes que já passaram por um filtro inicial da instituição financeira.

### 9.3 Limitações Conhecidas e Vieses
*   **Viés de Seleção:** Como os dados representam apenas empréstimos que foram aprovados no passado, o modelo não aprendeu o comportamento de perfis que sequer chegaram à etapa de crédito.
*   **Qualidade do Dado:** A variável `person_income` é tipicamente autodeclarada e não auditada, o que pode conter ruído.
*   **Ausência de Variável Macroeconômica:** O modelo não captura mudanças no cenário econômico (ex: crises, desemprego em massa), pois não há dimensão temporal nos dados.
*   **Associação vs Causalidade:** As importâncias das features indicam associação preditiva, não relações causais de inadimplência.

### 9.4 Cenários de Não Utilização
*   O modelo não deve ser usado como a única fonte de decisão para concessão de crédito.
*   Não deve ser aplicado a produtos financeiros diferentes (ex: cartões de crédito) sem um novo treinamento.
*   Não deve ser utilizado para públicos fora da distribuição de treino.

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 10. Como Executar

Esta seção descreve o passo a passo para reproduzir o ambiente, executar o pipeline de dados e iniciar a API de produção.

### 10.1 Pré-requisitos
Para executar este projeto, você precisará de:
- **Python 3.10+** instalado (o projeto foi originalmente desenvolvido e testado com Python 3.14).
- **Git** para clonar o repositório.
- **VS Code** (recomendado) ou qualquer IDE de sua preferência.
- Navegador Web (para acessar a documentação interativa da API via Swagger UI).

### 10.2 Configuração do Ambiente
Recomenda-se o uso de um ambiente virtual (`venv`) para isolar as dependências do projeto e evitar conflitos com outras bibliotecas da sua máquina.

```bash
# 1. Clone o repositório
git clone https://github.com/adrishinoda-arch/credit-risk-predictor.git
cd credit-risk-predictor

# 2. Crie o ambiente virtual
python -m venv .venv

# 3. Ative o ambiente virtual
# No Windows (PowerShell):
.venv\Scripts\Activate.ps1
# No Linux/Mac:
source .venv/bin/activate

# 4. Instale as dependências exatas listadas no projeto
pip install -r requirements.txt
```

### 10.3 Reproduzir o Projeto
O projeto está modularizado. Para reproduzir a jornada do dado desde a EDA até a serialização do modelo, execute os scripts na ordem numérica:

#### 10.3.1. Análise Exploratória (EDA)
python scripts/01_eda.py

#### 10.3.2. Limpeza Estrutural
python scripts/02_limpeza.py

#### 10.3.3. Feature Engineering
python scripts/03_feature_engineering.py

#### 10.3.4. Validação do Split e Pipeline
python scripts/04_split_pipeline.py

#### 10.3.5. Treinamento de Modelos
python scripts/05_modelagem.py

#### 10.3.6. Avaliação Financeira e Serialização do Modelo
python scripts/06_avaliacao_financeira.py

### 10.4 Rodar a API (FastAPI)

Com o modelo treinado e serializado, inicie o microsserviço localmente:

```bash
python -m uvicorn app.main:app --reload
```

A API estará disponível em http://127.0.0.1:8000.

### 10.5 Testando a API (Swagger UI)
Acesse a interface interativa no navegador: http://127.0.0.1:8000/docs

Teste o endpoint GET /health para verificar se o servidor e o modelo estão online.

No endpoint POST /predict, insira um JSON com os dados do cliente para receber a probabilidade e a ação recomendada:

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

## 11. Estrutura do Projeto

```text
credit-risk-predictor/
├── app/                  # API FastAPI (main.py, schemas.py)
├── data/                 # Dados brutos e processados (ignorados no Git)
├── docs/                 # Documentação (PRD.md, VIDEO_ROTEIRO.md)
├── models/               # Modelo treinado (credit_risk_model.joblib)
├── notebooks/            # Espaço para experimentação (Jupyter)
├── reports/              # Gráficos e tabelas gerados
├── scripts/              # Scripts de execução do pipeline
├── src/                  # Módulos de código (features, pipeline, config)
├── tests/                # Testes automatizados
├── .gitignore            # Regras de exclusão do Git
├── README.md             # Documentação principal
└── requirements.txt      # Dependências do projeto
```

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 12. Licença

Este projeto está licenciado sob a Licença MIT. O conjunto de dados (Credit Risk Dataset) é de domínio público e foi obtido no Kaggle.

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

## 13. Segurança da Informação e LGPD

*   **Dados Sensíveis:** A base contém informações financeiras (renda, valor do empréstimo, histórico de crédito). O modelo não expõe esses dados em logs de produção.
*   **Prevenção de Vieses:** Conforme documentado no Model Card, o modelo não deve ser a única fonte de decisão, mitigando vieses de exclusão de crédito.
*   **Segurança da API:** O uso do Pydantic valida estritamente os dados de entrada, evitando injeções ou falhas de processamento (retornando erro 422 para dados malformados).

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

---

## 14. Autoria

| | |
|---|---|
| **Nome** | Adriana Shinoda |
| **LinkedIn** | [adriana-shinoda](https://www.linkedin.com/in/adriana-shinoda-8577a651) |
| **E-mail** | adrishinoda@hotmail.com |
| **GitHub** | [adrishinoda-arch](https://github.com/adrishinoda-arch) |

<div align="right"><a href="#sumário">↑ Voltar ao Sumário</a></div>

