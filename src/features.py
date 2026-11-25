"""Feature engineering para o projeto CreditRisk Predictor.

Importado pelo pipeline de treino e pela API de inferencia,
garantindo transformacao IDENTICA nos dois ambientes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_comprometimento_renda(df: pd.DataFrame) -> pd.DataFrame:
    """Cria a feature `comprometimento_renda`.

    Definicao (exigencia do projeto):
        comprometimento_renda = (loan_amnt / person_income) * 100

    Protege contra divisao por zero e renda nao positiva (retorna NaN).
    """
    required = {"loan_amnt", "person_income"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Colunas obrigatorias ausentes: {sorted(missing)}")

    out = df.copy()
    safe_income = out["person_income"].where(out["person_income"] > 0, np.nan)
    out["comprometimento_renda"] = (out["loan_amnt"] / safe_income) * 100.0
    return out


if __name__ == "__main__":
    sample = pd.DataFrame(
        {
            "loan_amnt": [35000, 1000, 5000, 2000],
            "person_income": [59000, 9600, 0, np.nan],
        }
    )
    print(add_comprometimento_renda(sample))
