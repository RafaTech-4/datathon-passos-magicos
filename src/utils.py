
from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


LABELS_AMIGAVEIS = {
    "idade": "Idade",
    "ano_ingresso": "Ano de ingresso",
    "anos_na_pm": "Anos na Passos Mágicos",
    "IAN": "IAN",
    "IDA": "IDA",
    "IEG": "IEG",
    "IAA": "IAA",
    "IPS": "IPS",
    "IPP": "IPP",
    "IPV": "IPV",
    "INDE": "INDE",
    "defasagem": "Defasagem",
}


def renomear_coluna(nome: str) -> str:
    return LABELS_AMIGAVEIS.get(nome, nome.replace("_", " ").title())


def faixa_risco(prob: float) -> str:
    if prob < 0.30:
        return "Baixo risco"
    if prob < 0.60:
        return "Risco moderado"
    return "Alto risco"


def prioridade_acompanhamento(prob: float) -> str:
    if prob >= 0.75:
        return "Alta"
    if prob >= 0.45:
        return "Média"
    return "Baixa"


def recomendacao_risco(prob: float) -> str:
    if prob < 0.30:
        return "Acompanhamento regular. O aluno não apresenta sinais fortes de piora longitudinal."
    if prob < 0.60:
        return "Monitorar evolução acadêmica e engajamento. Vale revisar frequência, provas e rotina de estudos."
    return "Priorizar acompanhamento pedagógico e psicossocial. O perfil exige atenção preventiva mais próxima."


def formatar_percentual(valor: float) -> str:
    return f"{valor:.1%}"


def tabela_importancias(importancias: np.ndarray, nomes: List[str], top_n: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({
        "Variável": nomes,
        "Importância": importancias,
    }).sort_values("Importância", ascending=False).head(top_n)
    df["Variável"] = df["Variável"].apply(renomear_coluna)
    return df
