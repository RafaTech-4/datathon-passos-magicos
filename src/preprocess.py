
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


FASE_MAP = {
    0: "Alfa",
    1: "Fase 1",
    2: "Fase 2",
    3: "Fase 3",
    4: "Fase 4",
    5: "Fase 5",
    6: "Fase 6",
    7: "Fase 7",
    8: "Fase 8",
}

COLUNAS_NUMERICAS = [
    "idade", "anos_na_pm", "IAN", "IDA", "IEG", "IAA",
    "IPS", "IPP", "IPV", "INDE", "defasagem", "ano_ingresso"
]

COLUNAS_PREDICAO_RAW = [
    "idade", "ano_ingresso", "anos_na_pm", "IAN", "IDA", "IEG", "IAA",
    "IPS", "IPP", "IPV", "INDE", "defasagem", "genero", "instituicao_ensino"
]


def data_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "database.xlsx"


def carregar_base() -> pd.DataFrame:
    df = pd.read_excel(data_path())
    df = df.rename(columns={"ratio": "ano"}).copy()
    df.replace(["N/A", "Vazio"], np.nan, inplace=True)

    for col in COLUNAS_NUMERICAS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["fase_ciclo"] = df["fase_ideal_num"].map(FASE_MAP).fillna("Não informado")
    instituicao = df["instituicao_ensino"].copy()
    df["publico"] = np.where(
        instituicao.fillna("").str.contains("bolsa", case=False, na=False),
        "Bolsistas",
        np.where(
            instituicao.fillna("").str.contains("pública|publica", case=False, na=False),
            "Escola pública",
            "Outros"
        )
    )
    df["genero_display"] = df["genero"].fillna("Não informado")
    df["instituicao_display"] = df["instituicao_ensino"].fillna("Não informada")
    df["categoria_defasagem"] = df["defasagem"].apply(classificar_defasagem)
    return df


def classificar_defasagem(valor: float) -> str:
    if pd.isna(valor):
        return "Não informado"
    if valor >= 0:
        return "Em fase"
    if valor >= -2:
        return "Moderada"
    return "Severa"


def preparar_dados_modelo(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    base = df.copy()
    base["genero"] = base["genero"].fillna("Desconhecido")
    base["instituicao_ensino"] = base["instituicao_ensino"].fillna("Desconhecida")

    base_ordenada = base.sort_values(by=["ra", "ano"]).copy()
    base_ordenada["defasagem_ano_seguinte"] = base_ordenada.groupby("ra")["defasagem"].shift(-1)
    base_ml = base_ordenada.dropna(subset=["defasagem_ano_seguinte"]).copy()
    base_ml["alvo_risco_queda"] = (
        base_ml["defasagem_ano_seguinte"] < base_ml["defasagem"]
    ).astype(int)

    base_ml = pd.get_dummies(
        base_ml,
        columns=["genero", "instituicao_ensino"],
        drop_first=True
    )

    features_inuteis = [
        "ra", "turma", "nome", "fase", "fase_ideal_full", "fase_ideal_num",
        "atingiu_pv", "indicado", "pedra", "defasagem_ano_seguinte",
        "alvo_risco_queda", "fase_ciclo", "publico", "categoria_defasagem",
        "genero_display", "instituicao_display"
    ]
    x_cols = [c for c in base_ml.columns if c not in features_inuteis and c != "ano"]
    return base_ml, x_cols


def preparar_entrada_predicao(df_entrada: pd.DataFrame, colunas_modelo: List[str]) -> pd.DataFrame:
    base = df_entrada.copy()

    for col in COLUNAS_PREDICAO_RAW:
        if col not in base.columns:
            base[col] = np.nan

    base["genero"] = base["genero"].fillna("Desconhecido")
    base["instituicao_ensino"] = base["instituicao_ensino"].fillna("Desconhecida")

    for col in [c for c in COLUNAS_PREDICAO_RAW if c not in ("genero", "instituicao_ensino")]:
        base[col] = pd.to_numeric(base[col], errors="coerce")

    base = pd.get_dummies(
        base[COLUNAS_PREDICAO_RAW],
        columns=["genero", "instituicao_ensino"],
        drop_first=True
    )

    for col in colunas_modelo:
        if col not in base.columns:
            base[col] = 0

    base = base[colunas_modelo]
    return base
