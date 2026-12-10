
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PASTA_PROJETO = Path(__file__).resolve().parents[1]
PASTA_DATA = PASTA_PROJETO / "data"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados" / "eda"

CONTADORES = [
    "171_0",
    "666_0",
    "427_0",
    "837_0",
    "309_0",
    "835_0",
    "370_0",
    "100_0"
]

TAMANHO_BLOCO = 50000

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.2
})


def salvar_grafico(fig, nome):
    caminho = PASTA_RESULTADOS / nome
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[SALVO] {nome}")


def localizar_arquivo(*nomes):
    for nome in nomes:
        caminho = PASTA_DATA / nome

        if caminho.is_file():
            return caminho

    return PASTA_DATA / nomes[0]


def distribuicao_classes(caminho):
    print("\n1. Analisando distribuição das classes...")

    df = pd.read_csv(caminho)

    if not df["class_label"].isin(range(5)).all():
        raise ValueError("Classes inválidas na validação.")

    contagem = (
        df["class_label"]
        .value_counts()
        .reindex(range(5), fill_value=0)
    )

    if contagem.sum() == 0:
        raise ValueError("Arquivo de rótulos vazio.")

    percentual = contagem / contagem.sum() * 100

    tabela = pd.DataFrame({
        "Quantidade": contagem,
        "Percentual": percentual
    })

    print(tabela.round(2))

    fig, ax = plt.subplots(figsize=(10, 6))

    barras = ax.bar(
        contagem.index,
        contagem.values,
        color=[
            "#16a34a",
            "#84cc16",
            "#eab308",
            "#f97316",
            "#dc2626"
        ]
    )

    rotulos = [
        f"{n:,}\n({p:.2f}%)"
        for n, p in zip(contagem, percentual)
    ]

    ax.bar_label(barras, labels=rotulos, padding=4)
    ax.set_ylim(0, contagem.max() * 1.2)
    ax.set_title("Distribuição das classes - Validação")
    ax.set_xlabel("Classe de risco")
    ax.set_ylabel("Quantidade de veículos")
    ax.set_xticks(range(5))

    salvar_grafico(fig, "01_distribuicao_classes.png")


def distribuicao_reparos(caminho):
    print("\n2. Analisando ocorrência de reparos...")

    df = pd.read_csv(caminho)

    if not df["in_study_repair"].isin([0, 1]).all():
        raise ValueError("Rótulos de reparo inválidos.")

    contagem = (
        df["in_study_repair"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    if contagem.sum() == 0:
        raise ValueError("Arquivo de reparos vazio.")

    percentual = contagem / contagem.sum() * 100

    print(f"Total de veículos: {contagem.sum():,}")
    print(f"Sem reparo observado: {contagem[0]:,}")
    print(f"Com reparo observado: {contagem[1]:,}")
    print(f"Taxa de reparo: {percentual[1]:.2f}%")

    fig, ax = plt.subplots(figsize=(9, 6))

    barras = ax.bar(
        ["Sem reparo observado", "Com reparo observado"],
        contagem.values,
        color=["#2563eb", "#dc2626"]
    )

    ax.bar_label(
        barras,
        labels=[
            f"{n:,}\n({p:.2f}%)"
            for n, p in zip(contagem, percentual)
        ],
        padding=5
    )

    ax.set_ylim(0, contagem.max() * 1.2)
    ax.set_title("Ocorrência de reparos - Treinamento")
    ax.set_ylabel("Quantidade de veículos")

    salvar_grafico(fig, "02_distribuicao_reparos.png")


def analisar_leituras(caminho, selecionar_veiculo=False):
    print(f"\nProcessando {caminho.name}...")

    colunas = pd.read_csv(caminho, nrows=0).columns

    atributos = [
        coluna for coluna in colunas
        if coluna not in ["vehicle_id", "time_step"]
    ]

    ausentes = pd.Series(0, index=atributos, dtype="int64")

    total = 0
    veiculos = set()
    veiculo_selecionado = None
    historico = []

    for bloco in pd.read_csv(
        caminho,
        chunksize=TAMANHO_BLOCO,
        dtype={"vehicle_id": "string"}
    ):
        total += len(bloco)

        ausentes += bloco[atributos].isna().sum()

        veiculos.update(bloco["vehicle_id"].dropna())

        if selecionar_veiculo:

            if veiculo_selecionado is None:
                ids = bloco["vehicle_id"].dropna()

                if not ids.empty:
                    veiculo_selecionado = ids.iloc[0]

            if veiculo_selecionado is not None:
                amostra = bloco.loc[
                    bloco["vehicle_id"] == veiculo_selecionado,
                    ["vehicle_id", "time_step"] + CONTADORES
                ]

                if not amostra.empty:
                    historico.append(amostra.copy())

        print(
            f"\rLeituras processadas: {total:,}",
            end="",
            flush=True
        )

    print()

    if total == 0:
        raise ValueError(f"Arquivo vazio: {caminho.name}")

    percentual = ausentes / total * 100

    print(f"Veículos: {len(veiculos):,}")
    print(f"Leituras: {total:,}")
    print(f"Atributos: {len(atributos)}")

    df_historico = (
        pd.concat(historico, ignore_index=True)
        if historico else pd.DataFrame()
    )

    return percentual, df_historico


def valores_ausentes(treino, validacao):
    print("\n3. Gerando análise de valores ausentes...")

    tabela = pd.DataFrame({
        "Treinamento": treino,
        "Validação": validacao
    })

    ranking = (
        tabela.max(axis=1)
        .nlargest(15)
        .index
    )

    top15 = tabela.loc[ranking].iloc[::-1]

    fig, ax = plt.subplots(figsize=(11, 8))

    top15.plot(
        kind="barh",
        ax=ax,
        color=["#2563eb", "#f97316"]
    )

    ax.set_title("Top 15 atributos com valores ausentes")
    ax.set_xlabel("Valores ausentes (%)")
    ax.set_ylabel("Atributo")

    salvar_grafico(fig, "03_valores_ausentes.png")

    tabela.to_csv(
        PASTA_RESULTADOS / "valores_ausentes.csv",
        index_label="atributo"
    )

    print(tabela.loc[ranking].round(4))


def evolucao_contadores(historico):
    print("\n4. Analisando evolução dos contadores...")

    if historico.empty:
        print("[AVISO] Nenhum histórico disponível.")
        return

    historico = historico.sort_values("time_step")

    veiculo = historico["vehicle_id"].iloc[0]

    fig, eixos = plt.subplots(
        4, 2,
        figsize=(13, 12)
    )

    for ax, contador in zip(eixos.flat, CONTADORES):

        ax.plot(
            historico["time_step"],
            historico[contador],
            color="#2563eb",
            marker=".",
            linewidth=1.5
        )

        ax.set_title(f"Contador {contador}")
        ax.set_xlabel("Passo temporal")
        ax.set_ylabel("Valor registrado")

    fig.suptitle(
        f"Evolução dos contadores - Veículo {veiculo}",
        fontsize=16
    )

    salvar_grafico(fig, "04_evolucao_contadores.png")


def analisar_especificacoes(caminho_treino, caminho_val):
    print("\n5. Analisando especificações técnicas...")

    treino = pd.read_csv(caminho_treino)
    validacao = pd.read_csv(caminho_val)

    fig, eixos = plt.subplots(
        4, 2,
        figsize=(16, 18)
    )

    for i, ax in enumerate(eixos.flat):

        coluna = f"Spec_{i}"

        dist_treino = (
            treino[coluna]
            .astype("string")
            .fillna("Ausente")
            .value_counts(normalize=True) * 100
        )

        dist_val = (
            validacao[coluna]
            .astype("string")
            .fillna("Ausente")
            .value_counts(normalize=True) * 100
        )

        comparacao = pd.DataFrame({
            "Treinamento": dist_treino,
            "Validação": dist_val
        }).fillna(0).sort_index()

        comparacao.plot(
            kind="bar",
            ax=ax,
            color=["#2563eb", "#f97316"]
        )

        ax.set_title(coluna)
        ax.set_ylabel("Veículos (%)")
        ax.tick_params(axis="x", rotation=45)

    fig.suptitle(
        "Distribuição das especificações técnicas",
        fontsize=18
    )

    salvar_grafico(fig, "05_especificacoes_tecnicas.png")


def main():
    print("=" * 65)
    print("SCANIA COMPONENT X - ANÁLISE EXPLORATÓRIA")
    print("=" * 65)

    arquivos = {
        "train_ops": localizar_arquivo(
            "train_operational_readouts.csv"
        ),
        "train_tte": localizar_arquivo(
            "train_tte.csv"
        ),
        "train_specs": localizar_arquivo(
            "train_specifications.csv",
            "train_specification.csv"
        ),
        "val_ops": localizar_arquivo(
            "validation_operational_readouts.csv"
        ),
        "val_labels": localizar_arquivo(
            "validation_labels.csv"
        ),
        "val_specs": localizar_arquivo(
            "validation_specifications.csv",
            "validation_specification.csv"
        )
    }

    faltantes = [
        caminho.name
        for caminho in arquivos.values()
        if not caminho.is_file()
    ]

    if faltantes:
        print("\nArquivos necessários não encontrados:")

        for nome in faltantes:
            print(f"[PENDENTE] {nome}")

        print("\nInsira o dataset na pasta data.")
        print("Nenhum arquivo de teste foi acessado.")
        return 1

    PASTA_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    distribuicao_classes(arquivos["val_labels"])

    distribuicao_reparos(arquivos["train_tte"])

    missing_treino, historico = analisar_leituras(
        arquivos["train_ops"],
        selecionar_veiculo=True
    )

    missing_validacao, _ = analisar_leituras(
        arquivos["val_ops"]
    )

    valores_ausentes(
        missing_treino,
        missing_validacao
    )

    evolucao_contadores(historico)

    analisar_especificacoes(
        arquivos["train_specs"],
        arquivos["val_specs"]
    )

    print("\n" + "=" * 65)
    print("ANÁLISE EXPLORATÓRIA CONCLUÍDA")
    print(f"Resultados disponíveis em: {PASTA_RESULTADOS}")
    print("Nenhum arquivo de teste foi acessado.")
    print("=" * 65)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
