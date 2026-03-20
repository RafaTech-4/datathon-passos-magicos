
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.preprocess import (
    COLUNAS_PREDICAO_RAW,
    carregar_base,
    classificar_defasagem,
    preparar_entrada_predicao,
)
from src.utils import (
    faixa_risco,
    prioridade_acompanhamento,
    recomendacao_risco,
    tabela_importancias,
)

ROOT = Path(__file__).resolve().parent


def icon_path() -> str | None:
    candidato = ROOT / "assets" / "logo-quadrado-270x270.png"
    if candidato.exists():
        return str(candidato)
    return None


st.set_page_config(
    page_title="Passos Mágicos",
    page_icon=icon_path(),
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    .pm-card {
        --background: #f7f9fc;
        border: 1px solid #e6edf5;
        border-radius: 16px;
        padding: 18px 20px;
        height: 100%;
    }
    .pm-title {font-size: 1.05rem; font-weight: 600; margin-bottom: 0.35rem;}
    .pm-small {color: #f7f9fc; font-size: 0.95rem;}
    .pm-hero {
        background: linear-gradient(135deg, #f8fbff 0%, #eef5fb 100%);
        border: 1px solid #d9e8f4;
        border-radius: 18px;
        padding: 2px;
    }
    .metric-label {color: #52606d; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_base() -> pd.DataFrame:
    return carregar_base()


@st.cache_resource
def load_model():
    bundle = joblib.load(ROOT / "modelo_risco.pkl")
    cols = joblib.load(ROOT / "colunas_modelo.pkl")
    return bundle, cols


df = load_base()
bundle, colunas_modelo = load_model()
modelo = bundle["model"]
imputer = bundle["imputer"]
threshold = float(bundle.get("threshold", 0.2))
metrics_modelo = bundle.get("metrics", {})

logo_path = ROOT / "assets" / "logo.png"
menu = st.sidebar.radio(
    "Navegação",
    ["Início", "Painel analítico", "Predição individual", "Predição em lote"],
)

if menu == "Início":
    col1, col2 = st.columns([1, 2.2], vertical_alignment="center")
    with col1:
        if logo_path.exists():
            st.image(str(logo_path), width=260)
    with col2:
        st.title("Passos Mágicos")
        st.write(
            "Aplicação analítica e preditiva para apoiar a identificação antecipada de alunos "
            "com maior probabilidade de piora longitudinal no quadro de defasagem."
        )
        st.write(
            "A solução combina leitura histórica dos indicadores educacionais com um modelo de risco "
            "capaz de sinalizar estudantes que podem demandar atenção pedagógica e psicossocial prioritária."
        )

    st.markdown('<div class="pm-hero">', unsafe_allow_html=True)
    st.subheader("Quem é a Passos Mágicos")
    st.write(
        "A Associação Passos Mágicos atua na transformação da vida de crianças e jovens por meio da educação, "
        "integrando desempenho acadêmico, engajamento, autoavaliação, dimensões psicossociais e acompanhamento pedagógico."
    )
    st.write(
        "Nesta aplicação, a base histórica de 2022 a 2024 é usada para resumir tendências dos indicadores e "
        "operacionalizar uma solução preditiva de risco."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    anos = sorted(df["ano"].dropna().unique().tolist())
    alunos_unicos = df["ra"].nunique()
    indicadores = ["IAN", "IDA", "IEG", "IAA", "IPS", "IPP", "IPV", "INDE"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Alunos únicos", f"{alunos_unicos:,}".replace(",", "."))
    m2.metric("Registros históricos", f"{len(df):,}".replace(",", "."))
    m3.metric("Anos cobertos", f"{min(anos)} a {max(anos)}")
    m4.metric("Indicadores monitorados", str(len(indicadores)))

    st.markdown("### O que a aplicação entrega")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="pm-card"><div class="pm-title">Leitura histórica</div><div class="pm-small">Resumo da evolução de desempenho, engajamento e defasagem, com gráficos simples e filtros.</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="pm-card"><div class="pm-title">Risco individual</div><div class="pm-small">Estimativa da probabilidade de piora longitudinal no quadro de defasagem para um aluno específico.</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="pm-card"><div class="pm-title">Risco em lote</div><div class="pm-small">Processamento de planilhas com dashboard adaptativo e download do arquivo final enriquecido.</div></div>', unsafe_allow_html=True)

    
elif menu == "Painel analítico":
    st.title("Painel analítico")
    st.write("Leitura consolidada da base histórica.")

    with st.sidebar:
        st.markdown("### Filtros do painel")
        anos_sel = st.multiselect("Ano", sorted(df["ano"].dropna().unique().tolist()), default=sorted(df["ano"].dropna().unique().tolist()))
        fases_sel = st.multiselect("Fase", sorted(df["fase_ciclo"].dropna().unique().tolist(), key=lambda x: (x != "Alfa", x)), default=sorted(df["fase_ciclo"].dropna().unique().tolist(), key=lambda x: (x != "Alfa", x)))
        publicos_sel = st.multiselect("Público", sorted(df["publico"].dropna().unique().tolist()), default=sorted(df["publico"].dropna().unique().tolist()))
        genero_sel = st.multiselect("Gênero", sorted(df["genero_display"].dropna().unique().tolist()), default=sorted(df["genero_display"].dropna().unique().tolist()))

    base = df[
        df["ano"].isin(anos_sel)
        & df["fase_ciclo"].isin(fases_sel)
        & df["publico"].isin(publicos_sel)
        & df["genero_display"].isin(genero_sel)
    ].copy()

    if base.empty:
        st.warning("Nenhum registro encontrado com os filtros selecionados.")
        st.stop()

    taxa_def = (base["categoria_defasagem"] != "Em fase").mean()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Alunos únicos", f"{base['ra'].nunique():,}".replace(",", "."))
    k2.metric("Registros", f"{len(base):,}".replace(",", "."))
    k3.metric("Média INDE", f"{base['INDE'].mean():.2f}")
    k4.metric("Média IDA", f"{base['IDA'].mean():.2f}")
    k5.metric("% com defasagem", f"{taxa_def:.1%}")

    st.markdown("### Evolução dos principais indicadores")
    evolucao = (
        base.groupby("ano", as_index=False)[["INDE", "IDA", "IEG"]]
        .mean()
        .round(2)
        .melt(id_vars="ano", var_name="Indicador", value_name="Média")
    )
    fig1 = px.line(
        evolucao,
        x="ano",
        y="Média",
        color="Indicador",
        markers=True,
        line_shape="linear",
    )
    fig1.update_xaxes(type="category", title="Ano")
    fig1.update_yaxes(title="Média")
    st.plotly_chart(fig1, use_container_width=True)
    st.caption("Leitura: este gráfico resume a trajetória média dos indicadores centrais ao longo do tempo, facilitando a comparação entre desempenho, engajamento e nota global.")

    st.markdown("### Comparação por fase")
    fase_resumo = (
        base.groupby("fase_ciclo", as_index=False)[["INDE", "IDA", "IEG"]]
        .mean()
        .round(2)
    )
    ordem_fases = ["Alfa", "Fase 1", "Fase 2", "Fase 3", "Fase 4", "Fase 5", "Fase 6", "Fase 7", "Fase 8"]
    fase_resumo["fase_ciclo"] = pd.Categorical(fase_resumo["fase_ciclo"], categories=ordem_fases, ordered=True)
    fase_resumo = fase_resumo.sort_values("fase_ciclo")

    col_a, col_b = st.columns(2)
    with col_a:
        fig2 = px.bar(fase_resumo, x="fase_ciclo", y="IDA", text_auto=".2f")
        fig2.update_xaxes(title="Fase")
        fig2.update_yaxes(title="IDA médio")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Leitura: destaca em quais fases o desempenho acadêmico médio está mais alto ou mais baixo.")
    with col_b:
        fig3 = px.bar(fase_resumo, x="fase_ciclo", y="IEG", text_auto=".2f")
        fig3.update_xaxes(title="Fase")
        fig3.update_yaxes(title="IEG médio")
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("Leitura: mostra como o engajamento varia entre as fases e ajuda a localizar grupos com maior risco de desmobilização.")

    st.markdown("### Defasagem por ano")
    defasagem_ano = (
        base.groupby(["ano", "categoria_defasagem"], as_index=False)
        .size()
        .rename(columns={"size": "Quantidade"})
    )
    fig4 = px.bar(
        defasagem_ano,
        x="ano",
        y="Quantidade",
        color="categoria_defasagem",
        barmode="stack",
        category_orders={"categoria_defasagem": ["Severa", "Moderada", "Em fase", "Não informado"]},
    )
    fig4.update_xaxes(type="category", title="Ano")
    fig4.update_yaxes(title="Quantidade de registros")
    st.plotly_chart(fig4, use_container_width=True)
    st.caption("Leitura: consolida a distribuição da defasagem em faixas.")

    st.markdown("### Relação entre engajamento e desempenho")
    amostra = base.sample(min(len(base), 800), random_state=42)
    fig5 = px.scatter(
        amostra,
        x="IEG",
        y="IDA",
        color="categoria_defasagem",
        hover_data=["ano", "fase_ciclo", "publico"],
        opacity=0.65,
    )
    fig5.update_xaxes(title="IEG")
    fig5.update_yaxes(title="IDA")
    st.plotly_chart(fig5, use_container_width=True)
    st.caption("Leitura: em geral, alunos mais engajados tendem a apresentar melhor desempenho, enquanto concentrações em faixas de baixa pontuação sinalizam atenção preventiva.")

    st.markdown("### Variáveis mais influentes no modelo")
    importancias = tabela_importancias(modelo.feature_importances_, colunas_modelo, top_n=10)
    fig6 = px.bar(importancias.sort_values("Importância"), x="Importância", y="Variável", orientation="h", text_auto=".3f")
    st.plotly_chart(fig6, use_container_width=True)
    st.caption("Leitura: este ranking mostra quais variáveis mais pesam na decisão do modelo preditivo.")

elif menu == "Predição individual":
    st.title("Predição individual")
    st.write("Preencha os dados do aluno para estimar a probabilidade de piora longitudinal no quadro de defasagem.")

    c1, c2, c3 = st.columns(3)
    with c1:
        idade = st.number_input("Idade", min_value=6, max_value=30, value=12)
        ano_ingresso = st.number_input("Ano de ingresso", min_value=2016, max_value=2030, value=2022)
        anos_na_pm = st.number_input("Anos na Passos Mágicos", min_value=0, max_value=15, value=2)
        genero = st.selectbox("Gênero", ["Feminino", "Masculino", "Desconhecido"])
    with c2:
        ian = st.number_input("IAN", min_value=0.0, max_value=10.0, value=5.0, step=0.1)
        ida = st.number_input("IDA", min_value=0.0, max_value=10.0, value=6.0, step=0.1)
        ieg = st.number_input("IEG", min_value=0.0, max_value=10.0, value=8.0, step=0.1)
        iaa = st.number_input("IAA", min_value=0.0, max_value=10.0, value=7.0, step=0.1)
    with c3:
        ips = st.number_input("IPS", min_value=0.0, max_value=10.0, value=7.0, step=0.1)
        ipp = st.number_input("IPP", min_value=0.0, max_value=10.0, value=5.0, step=0.1)
        ipv = st.number_input("IPV", min_value=0.0, max_value=10.0, value=7.0, step=0.1)
        inde = st.number_input("INDE", min_value=0.0, max_value=10.0, value=7.0, step=0.1)

    col4, col5 = st.columns(2)
    with col4:
        defasagem = st.number_input("Defasagem", min_value=-5, max_value=3, value=-1)
    with col5:
        instituicao = st.selectbox(
            "Instituição de ensino",
            [
                "Escola Pública",
                "Bolsista Universitário",
                "Rede Decisão",
                "Privada",
                "Privada - Pagamento por *Empresa Parceira",
                "Privada *Parcerias com Bolsa 100%",
                "Escola JP II",
                "Concluiu o 3º EM",
                "Nenhuma das opções acima",
                "Desconhecida",
            ],
        )

    if st.button("Calcular risco", type="primary"):
        entrada_raw = pd.DataFrame([{
            "idade": idade,
            "ano_ingresso": ano_ingresso,
            "anos_na_pm": anos_na_pm,
            "IAN": ian,
            "IDA": ida,
            "IEG": ieg,
            "IAA": iaa,
            "IPS": ips,
            "IPP": ipp,
            "IPV": ipv,
            "INDE": inde,
            "defasagem": defasagem,
            "genero": genero,
            "instituicao_ensino": instituicao,
        }])

        entrada = preparar_entrada_predicao(entrada_raw, colunas_modelo)
        entrada_imp = imputer.transform(entrada)
        prob = modelo.predict_proba(entrada_imp)[0, 1]
        pred = int(prob >= threshold)

        a, b, c = st.columns(3)
        a.metric("Probabilidade de risco", f"{prob:.1%}")
        b.metric("Faixa de risco", faixa_risco(prob))
        c.metric("Prioridade", prioridade_acompanhamento(prob))

        if pred == 1:
            st.error("Classificação final: perfil com risco de piora longitudinal.")
        else:
            st.success("Classificação final: perfil sem sinal forte de piora longitudinal.")

        st.info(recomendacao_risco(prob))

elif menu == "Predição em lote":
    st.title("Predição em lote")
    st.write("Envie um CSV com os dados dos alunos. O arquivo será validado, pontuado e devolvido com as probabilidades de risco.")

    template = pd.DataFrame(
        [{
            "idade": 12,
            "ano_ingresso": 2022,
            "anos_na_pm": 2,
            "IAN": 5.0,
            "IDA": 6.0,
            "IEG": 8.0,
            "IAA": 7.0,
            "IPS": 7.0,
            "IPP": 5.0,
            "IPV": 7.0,
            "INDE": 7.0,
            "defasagem": -1,
            "genero": "Feminino",
            "instituicao_ensino": "Escola Pública",
        }]
    )
    csv_template = template.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Baixar modelo de planilha",
        data=csv_template,
        file_name="template_predicao_passos_magicos.csv",
        mime="text/csv",
    )

    arquivo = st.file_uploader("Upload do CSV", type=["csv"])

    if arquivo is not None:
        lote = pd.read_csv(arquivo)
        faltantes = [c for c in COLUNAS_PREDICAO_RAW if c not in lote.columns]

        if faltantes:
            st.error("O arquivo não contém todas as colunas esperadas.")
            st.write("Colunas faltantes:", faltantes)
            st.stop()

        entrada = preparar_entrada_predicao(lote, colunas_modelo)
        entrada_imp = imputer.transform(entrada)
        probs = modelo.predict_proba(entrada_imp)[:, 1]

        resultado = lote.copy()
        resultado["probabilidade_risco"] = probs
        resultado["faixa_risco"] = resultado["probabilidade_risco"].apply(faixa_risco)
        resultado["prioridade"] = resultado["probabilidade_risco"].apply(prioridade_acompanhamento)
        resultado["predicao_modelo"] = (resultado["probabilidade_risco"] >= threshold).astype(int)

        st.markdown("### Resumo do lote")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Registros recebidos", f"{len(resultado):,}".replace(",", "."))
        r2.metric("Probabilidade média", f"{resultado['probabilidade_risco'].mean():.1%}")
        r3.metric("Alto risco", f"{(resultado['faixa_risco'] == 'Alto risco').mean():.1%}")
        r4.metric("Prioridade alta", f"{(resultado['prioridade'] == 'Alta').mean():.1%}")

        col_a, col_b = st.columns(2)
        with col_a:
            fig_l1 = px.histogram(resultado, x="probabilidade_risco", nbins=20)
            fig_l1.update_xaxes(title="Probabilidade de risco")
            fig_l1.update_yaxes(title="Quantidade")
            st.plotly_chart(fig_l1, use_container_width=True)
            st.caption("Leitura: mostra como o risco previsto se distribui no lote enviado.")
        with col_b:
            faixa_df = resultado["faixa_risco"].value_counts().rename_axis("Faixa").reset_index(name="Quantidade")
            fig_l2 = px.bar(faixa_df, x="Faixa", y="Quantidade", text_auto=True)
            st.plotly_chart(fig_l2, use_container_width=True)
            st.caption("Leitura: classifica o lote em baixo, moderado e alto risco para facilitar priorização.")

        st.markdown("### Registros com maior probabilidade")
        top_cols = [c for c in ["idade", "ano_ingresso", "IDA", "IEG", "INDE", "defasagem", "genero", "instituicao_ensino"] if c in resultado.columns]
        st.dataframe(
            resultado.sort_values("probabilidade_risco", ascending=False)[top_cols + ["probabilidade_risco", "faixa_risco", "prioridade"]].head(20),
            use_container_width=True,
        )

        csv_resultado = resultado.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Baixar resultado do lote",
            data=csv_resultado,
            file_name="resultado_predicao_passos_magicos.csv",
            mime="text/csv",
        )
