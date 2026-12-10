
from pathlib import Path

import numpy as np
import pandas as pd


RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "resultados" / "analise_vies"

MINIMO_POSITIVOS = 20

ESPECIFICACOES = [f"Spec_{i}" for i in range(8)]


def calcular_metricas(dados):
    real = dados["classe_real"] > 0
    previsto = dados["classe_prevista"] > 0

    tp = int((real & previsto).sum())
    tn = int((~real & ~previsto).sum())
    fp = int((~real & previsto).sum())
    fn = int((real & ~previsto).sum())

    positivos = tp + fn
    negativos = tn + fp

    return {
        "total_veiculos": len(dados),
        "positivos_reais": positivos,
        "negativos_reais": negativos,
        "verdadeiros_positivos": tp,
        "verdadeiros_negativos": tn,
        "falsos_positivos": fp,
        "falsos_negativos": fn,
        "recall_risco": tp / positivos if positivos else np.nan,
        "taxa_falsos_positivos": fp / negativos if negativos else np.nan,
        "precisao_risco": tp / (tp + fp) if tp + fp else np.nan,
        "acuracia_multiclasse": (
            dados["classe_real"] == dados["classe_prevista"]
        ).mean(),
        "custo_total": dados["custo_modelo"].sum(),
        "custo_medio": dados["custo_modelo"].mean(),
        "custo_sem_ia": dados["custo_sem_ia"].sum(),
        "economia_total": dados["economia_individual"].sum(),
        "suporte_recall": (
            "Suficiente"
            if positivos >= MINIMO_POSITIVOS
            else "Baixo"
        ),
    }


def percentual(valor):
    return f"{valor:.2%}" if pd.notna(valor) else "Indefinido"


def main():
    print("=" * 65)
    print("SCANIA - ANALISE DE VIES POR SUBGRUPOS")
    print("=" * 65)

    print("\n[1/5] Carregando dados...")

    previsoes = pd.read_csv(
        RAIZ
        / "resultados"
        / "avaliacao_final"
        / "previsoes_teste.csv"
    )

    especificacoes = pd.read_csv(
        RAIZ / "data" / "test_specifications.csv"
    )

    print("\n[2/5] Validando integridade...")

    if previsoes["vehicle_id"].isna().any():
        raise ValueError("IDs ausentes nas previsoes.")

    if especificacoes["vehicle_id"].isna().any():
        raise ValueError("IDs ausentes nas especificacoes.")

    dados = previsoes.merge(
        especificacoes,
        on="vehicle_id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not dados["_merge"].eq("both").all():
        raise ValueError("Existem IDs sem correspondencia.")

    dados = dados.drop(columns="_merge")

    for coluna in ["classe_real", "classe_prevista"]:
        if not dados[coluna].isin(range(5)).all():
            raise ValueError(f"Classes invalidas em {coluna}")

    for coluna in [
        "custo_modelo",
        "custo_sem_ia",
        "economia_individual",
    ]:
        if not np.isfinite(dados[coluna]).all():
            raise ValueError(f"Valores invalidos em {coluna}")

    if not np.allclose(
        dados["custo_sem_ia"] - dados["custo_modelo"],
        dados["economia_individual"],
    ):
        raise ValueError("Inconsistencia nos valores de economia.")

    print(f"Veiculos validados: {len(dados)}")

    print("\n[3/5] Calculando metricas por subgrupo...")

    geral = calcular_metricas(dados)
    registros = []

    for especificacao in ESPECIFICACOES:
        categorias = dados[especificacao].fillna("Ausente")

        for categoria, grupo in dados.groupby(categorias):
            metricas = calcular_metricas(grupo)

            registros.append({
                "especificacao": especificacao,
                "categoria": categoria,
                **metricas,
                "diferenca_recall_pp": (
                    metricas["recall_risco"]
                    - geral["recall_risco"]
                ) * 100,
            })

    resultados = pd.DataFrame(registros)

    comparaveis = resultados[
        resultados["positivos_reais"] >= MINIMO_POSITIVOS
    ].copy()

    diferencas = []

    for especificacao, grupos in comparaveis.groupby(
        "especificacao"
    ):
        if len(grupos) < 2:
            continue

        menor = grupos.loc[grupos["recall_risco"].idxmin()]
        maior = grupos.loc[grupos["recall_risco"].idxmax()]

        diferencas.append({
            "especificacao": especificacao,
            "categoria_menor_recall": menor["categoria"],
            "menor_recall": menor["recall_risco"],
            "categoria_maior_recall": maior["categoria"],
            "maior_recall": maior["recall_risco"],
            "diferenca_pp": (
                maior["recall_risco"] - menor["recall_risco"]
            ) * 100,
        })

    tabela_diferencas = pd.DataFrame(
        diferencas,
        columns=[
            "especificacao",
            "categoria_menor_recall",
            "menor_recall",
            "categoria_maior_recall",
            "maior_recall",
            "diferenca_pp",
        ],
    ).sort_values("diferenca_pp", ascending=False)

    print("\n[4/5] Apresentando resultados...")

    print(f"Recall geral: {percentual(geral['recall_risco'])}")
    print(
        "Taxa geral de falsos positivos: "
        f"{percentual(geral['taxa_falsos_positivos'])}"
    )
    print(f"Subgrupos analisados: {len(resultados)}")
    print(f"Subgrupos com suporte minimo: {len(comparaveis)}")

    colunas = [
        "especificacao",
        "categoria",
        "total_veiculos",
        "positivos_reais",
        "recall_risco",
        "taxa_falsos_positivos",
        "custo_medio",
        "suporte_recall",
    ]

    print("\nMETRICAS POR SUBGRUPO")
    print(resultados[colunas].round(4).to_string(index=False))

    print("\nDIFERENCAS DE RECALL ENTRE CATEGORIAS")
    print(tabela_diferencas.round(4).to_string(index=False))

    print("\n[5/5] Salvando evidencias...")

    SAIDA.mkdir(parents=True, exist_ok=True)

    resultados.to_csv(
        SAIDA / "metricas_por_subgrupo.csv",
        index=False,
    )

    tabela_diferencas.to_csv(
        SAIDA / "diferencas_recall.csv",
        index=False,
    )

    pd.DataFrame([geral]).to_csv(
        SAIDA / "metricas_gerais.csv",
        index=False,
    )

    relatorio = [
        "# Analise de vies - Scania Component X",
        "",
        "## Metodologia",
        "",
        "Analise descritiva das previsoes congeladas do teste oficial.",
        "Os subgrupos foram definidos pelas especificacoes Spec_0 a Spec_7.",
        "A metrica principal e o recall de risco, considerando classes 1 a 4.",
        f"Adotou-se um minimo exploratorio de {MINIMO_POSITIVOS} "
        "casos positivos por categoria para comparar recall.",
        "",
        "## Resultados gerais",
        "",
        f"- Veiculos: {len(dados)}",
        f"- Recall de risco: {percentual(geral['recall_risco'])}",
        "- Taxa de falsos positivos: "
        f"{percentual(geral['taxa_falsos_positivos'])}",
        f"- Subgrupos analisados: {len(resultados)}",
        f"- Subgrupos com suporte minimo: {len(comparaveis)}",
        "",
        "## Diferencas observadas",
        "",
    ]

    if tabela_diferencas.empty:
        relatorio.append(
            "Nao existem categorias suficientes para comparacoes "
            "com o suporte minimo definido."
        )

    for _, linha in tabela_diferencas.iterrows():
        relatorio.append(
            f"- {linha['especificacao']}: "
            f"{linha['categoria_menor_recall']} apresentou recall de "
            f"{percentual(linha['menor_recall'])}, enquanto "
            f"{linha['categoria_maior_recall']} apresentou "
            f"{percentual(linha['maior_recall'])}. "
            f"Diferenca de {linha['diferenca_pp']:.2f} pontos percentuais."
        )

    relatorio.extend([
        "",
        "## Possiveis causas",
        "",
        "Desbalanceamento entre categorias, menor representatividade "
        "no treinamento e diferencas nos padroes operacionais podem "
        "contribuir para as disparidades. Essas hipoteses nao foram "
        "confirmadas causalmente.",
        "",
        "## Mitigacao proposta",
        "",
        "Investigar a representatividade dos subgrupos no treinamento, "
        "avaliar estrategias de balanceamento e monitorar o desempenho "
        "por configuracao em dados independentes.",
        "",
        "## Limitacoes",
        "",
        "As especificacoes sao anonimizadas e os subgrupos podem "
        "se sobrepor. Amostras pequenas produzem estimativas instaveis.",
        "O suporte minimo adotado nao garante significancia estatistica.",
        "As diferencas observadas nao comprovam vies sistematico.",
        "Nenhum ajuste ou retreinamento foi realizado apos o teste.",
    ])

    (SAIDA / "relatorio_vies.md").write_text(
        "\n".join(relatorio),
        encoding="utf-8",
    )

    print(f"\nResultados salvos em: {SAIDA}")
    print("Nenhum retreinamento realizado.")
    print("ANALISE DE VIES CONCLUIDA.")


if __name__ == "__main__":
    main()
