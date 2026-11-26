"""Contratos de entrada e saída da API usando Pydantic."""
from pydantic import BaseModel, Field

class PredictRequest(BaseModel):
    """Schema dos dados de entrada enviados pelo cliente."""
    person_age: int = Field(..., description="Idade do solicitante")
    person_income: float = Field(..., gt=0, description="Renda anual")
    person_home_ownership: str = Field(..., description="Tipo de moradia (RENT, OWN, MORTGAGE, OTHER)")
    person_emp_length: float = Field(..., description="Tempo de emprego em anos")
    loan_intent: str = Field(..., description="Motivo do empréstimo")
    loan_grade: str = Field(..., description="Grade de risco do empréstimo (A a G)")
    loan_amnt: float = Field(..., description="Valor solicitado do empréstimo")
    loan_int_rate: float | None = Field(None, description="Taxa de juros (pode ser nulo)")
    cb_person_default_on_file: str = Field(..., description="Histórico de inadimplência (Y/N)")
    cb_person_cred_hist_length: int = Field(..., description="Tempo de histórico de crédito")

class PredictResponse(BaseModel):
    """Schema da resposta com o resultado da predição."""
    probabilidade_inadimplencia: float = Field(..., description="Probabilidade estimada (0 a 1)")
    classificacao_risco: str = Field(..., description="BAIXO, MEDIO ou ALTO")
    acao_recomendada: str = Field(..., description="APROVAR, ANALISE_MANUAL ou NEGAR")
    threshold_aplicado: float = Field(..., description="Ponto de corte utilizado (0.25)")