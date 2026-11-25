"""Pipeline de pré-processamento e modelagem.

Garante que todas as transformações estatísticas (imputação, scaling, OHE)
e o balanceamento (SMOTE) ocorram ESTRITAMENTE dentro do conjunto de treino,
evitando Data Leakage para o conjunto de teste ou produção.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from src.config import RANDOM_STATE

def build_pipeline(model, use_smote=True):
    """Constrói o pipeline completo com anti-leakage.
    
    Parameters
    ----------
    model : estimador do scikit-learn
        O modelo de classificação (ex: LogisticRegression, RandomForestClassifier).
    use_smote : bool, default=True
        Se True, aplica SMOTE no treino.
    """
    
    # 1. Definição das colunas (loan_percent_income foi omitida intencionalmente)
    num_cols = ["person_age", "person_income", "person_emp_length", 
                "loan_amnt", "loan_int_rate", "cb_person_cred_hist_length", 
                "comprometimento_renda"]
    
    cat_cols = ["person_home_ownership", "loan_intent", "loan_grade", 
                "cb_person_default_on_file"]
    
    # 2. Transformações Numéricas: Imputação (mediana) + Escalonamento
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # 3. Transformações Categóricas: Imputação (moda) + OneHotEncoding
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # 4. ColumnTransformer: junta os dois e descarta o resto (loan_percent_income)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ],
        remainder='drop'
    )
    
    # 5. Pipeline Final
    if use_smote:
        # ImbPipeline garante que o SMOTE só roda no .fit() e é ignorado no .predict()
        pipeline = ImbPipeline(steps=[
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=RANDOM_STATE)),
            ('classifier', model)
        ])
    else:
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
    return pipeline