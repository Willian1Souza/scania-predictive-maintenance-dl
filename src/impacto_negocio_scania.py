
from pathlib import Path

import numpy as np
import pandas as pd


RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "resultados" / "impacto_negocio"


def main():
    print("=" * 65)
    print("SCANIA - SIMULACAO DE IMPACTO DE NEGOCIO")
    print("=" * 65)

    print("\n[1/5] Carregando resultados do teste oficial...")

    dados = pd.read_csv(
        RAIZ / "resultados" / "avaliacao_final" / "previsoes_teste.csv"
    )

    with np.load(
        RAIZ / "models" / "bundle_inferencia.npz",
        allow_pickle=False,
    ) as bundle:
        matriz = bundle["matriz_custo"].astype(float)

    if matriz.shape != (5, 5):
        raise ValueError("Matriz de custos invalida.")

    if not np.isfinite(matriz).all() or (matriz < 0).any():
        raise ValueError("Custos invalidos.")

    if len(dados) != 5045:
        raise ValueError("Quantidade inesperada de veiculos.")

    if dados["vehicle_id"].isna().any():
        raise ValueError("IDs ausentes.")

    if dados["vehicle_id"].duplicated().any():
        raise ValueError("IDs duplicados.")

    for coluna in ["classe_real", "classe_prevista"]:
        if not dados[coluna].isin(range(5)).all():
            raise ValueError(f"Classes invalidas em {coluna}.")

    real = dados["classe_real"].to_numpy(dtype=int)
    previsto = dados["classe_prevista"].to_numpy(dtype=int)

    sem_ia = matriz[real, 0]
    com_ia = matriz[real, previsto]

    if not np.allclose(sem_ia, dados["custo_sem_ia"]):
        raise ValueError("Divergencia no custo sem IA.")

    if not np.allclose(com_ia, dados["custo_modelo"]):
        raise ValueError("Divergencia no custo com IA.")

    print("\n[2/5] Calculando impacto por tipo de decisao...")

    grupos = {
        "Verdadeiro negativo": (real == 0) & (previsto == 0),
        "Falso positivo": (real == 0) & (previsto > 0),
        "Falso negativo": (real > 0) & (previsto == 0),
        "Acerto de classe de risco": (real > 0) & (real == previsto),
        "Urgencia subestimada": (previsto > 0) & (previsto < real),
        "Urgencia superestimada": (real > 0) & (previsto > real),
    }

    registros = []

    for nome, mascara in grupos.items():
        custo_sem = float(sem_ia[mascara].sum())
        custo_com = float(com_ia[mascara].sum())

        registros.append({
            "tipo_decisao": nome,
            "quantidade": int(mascara.sum()),
            "custo_sem_ia": custo_sem,
            "custo_com_ia": custo_com,
            "economia": custo_sem - custo_com,
        })

    impacto = pd.DataFrame(registros)

    if impacto["quantidade"].sum() != len(dados):
        raise ValueError("Classificacao de decisoes inconsistente.")

    ganhos = pd.DataFrame({
        "classe_real": range(5),
        "custo_sem_ia": matriz[:, 0],
        "custo_acerto": np.diag(matriz),
        "ganho_por_acerto": matriz[:, 0] - np.diag(matriz),
    })

    print(impacto.to_string(index=False))

    print("\n[3/5] Simulando tres cenarios...")

    cenarios = [
        ("Pessimista", 0.75, 1.25),
        ("Realista", 1.00, 1.00),
        ("Otimista", 1.25, 0.75),
    ]

    resultados = []

    for nome, fator_subestimacao, fator_superestimacao in cenarios:
        matriz_cenario = matriz.copy()

        for classe_real in range(5):
            for classe_prevista in range(5):
                if classe_prevista < classe_real:
                    matriz_cenario[classe_real, classe_prevista] *= (
                        fator_subestimacao
                    )
                elif classe_prevista > classe_real:
                    matriz_cenario[classe_real, classe_prevista] *= (
                        fator_superestimacao
                    )

        custo_sem = float(matriz_cenario[real, 0].sum())
        custo_com = float(matriz_cenario[real, previsto].sum())
        economia = custo_sem - custo_com

        resultados.append({
            "cenario": nome,
            "fator_subestimacao": fator_subestimacao,
            "fator_superestimacao": fator_superestimacao,
            "custo_sem_ia": custo_sem,
            "custo_com_ia": custo_com,
            "economia": economia,
            "reducao_percentual": (
                100 * economia / custo_sem if custo_sem else np.nan
            ),
        })

    simulacao = pd.DataFrame(resultados)

    print(simulacao.round(2).to_string(index=False))

    print("\n[4/5] Salvando evidencias...")

    SAIDA.mkdir(parents=True, exist_ok=True)

    impacto.to_csv(
        SAIDA / "impacto_por_decisao.csv",
        index=False,
    )

    simulacao.to_csv(
        SAIDA / "cenarios_negocio.csv",
        index=False,
    )

    ganhos.to_csv(
        SAIDA / "ganhos_por_acerto.csv",
        index=False,
    )

    pd.DataFrame(
        matriz,
        index=range(5),
        columns=range(5),
    ).to_csv(SAIDA / "matriz_custos.csv")

    print("\n[5/5] Gerando relatorio...")

    relatorio = [
        "# Impacto de negocio - Scania Component X",
        "",
        "## Metodologia",
        "",
        "Foram utilizadas as previsoes congeladas dos 5.045 veiculos "
        "do teste oficial e a matriz de custos do projeto.",
        "",
        "O cenario sem IA assume a previsao constante da classe 0.",
        "Trata-se de uma referencia simulada, e nao de uma politica "
        "de manutencao real observada.",
        "",
        "## Regra de decisao",
        "",
        "O modelo seleciona a classe que minimiza o custo esperado, "
        "calculado a partir das probabilidades calibradas e da matriz "
        "de custos.",
        "A regra foi definida antes da avaliacao final.",
        "Nao existe um unico limiar binario fixo.",
        "",
        "## Premissas dos cenarios",
        "",
        "- Pessimista: custos de subestimacao reduzidos em 25% "
        "e custos de superestimacao aumentados em 25%.",
        "- Realista: matriz de custos original.",
        "- Otimista: custos de subestimacao aumentados em 25% "
        "e custos de superestimacao reduzidos em 25%.",
        "",
        "## Resultados",
        "",
    ]

    for _, linha in simulacao.iterrows():
        relatorio.extend([
            f"### {linha['cenario']}",
            "",
            f"- Custo sem IA: {linha['custo_sem_ia']:.2f}",
            f"- Custo com IA: {linha['custo_com_ia']:.2f}",
            f"- Economia: {linha['economia']:.2f}",
            f"- Reducao: {linha['reducao_percentual']:.2f}%",
            "",
        ])

    relatorio.extend([
        "## Ganhos por acerto",
        "",
    ])

    for _, linha in ganhos.iterrows():
        relatorio.append(
            f"- Classe {int(linha['classe_real'])}: "
            f"{linha['ganho_por_acerto']:.2f} unidades "
            "de custo evitadas por acerto, em relacao a classe 0."
        )

    relatorio.extend([
        "",
        "## Limitacoes",
        "",
        "Os custos representam unidades da matriz Scania, nao reais.",
        "Os fatores de 25% sao hipoteses de sensibilidade, "
        "nao estimativas financeiras verificadas.",
        "O cenario realista corresponde apenas a matriz original.",
        "Nao foram considerados custos de implantacao e operacao.",
        "As decisoes originais foram mantidas em todos os cenarios.",
        "Nenhum modelo foi retreinado ou recalibrado.",
    ])

    (SAIDA / "relatorio_impacto.md").write_text(
        "\n".join(relatorio),
        encoding="utf-8",
    )

    print(f"\nResultados salvos em: {SAIDA}")
    print("SIMULACAO DE IMPACTO CONCLUIDA.")


if __name__ == "__main__":
    main()
