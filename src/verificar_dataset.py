
from pathlib import Path
import pandas as pd

PASTA_PROJETO = Path(__file__).resolve().parents[1]
PASTA_DATA = PASTA_PROJETO / "data"

ARQUIVOS = {
    "train_operational_readouts.csv": ["vehicle_id", "time_step"],
    "train_tte.csv": [
        "vehicle_id",
        "in_study_repair",
        "length_of_study_time_step"
    ],
    "train_specifications.csv": [
        "vehicle_id", *[f"Spec_{i}" for i in range(8)]
    ],
    "validation_operational_readouts.csv": [
        "vehicle_id", "time_step"
    ],
    "validation_labels.csv": ["vehicle_id", "class_label"],
    "validation_specifications.csv": [
        "vehicle_id", *[f"Spec_{i}" for i in range(8)]
    ]
}

ARQUIVOS_TESTE = [
    "test_operational_readouts.csv",
    "test_labels.csv",
    "test_specifications.csv"
]


def verificar_arquivo(nome, colunas):
    caminho = PASTA_DATA / nome

    if not caminho.is_file():
        print(f"[PENDENTE] {nome}")
        return False

    try:
        tamanho = caminho.stat().st_size / (1024 ** 2)
        cabecalho = pd.read_csv(caminho, nrows=0)
        ausentes = set(colunas) - set(cabecalho.columns)

        if ausentes:
            print(f"[ERRO] {nome}: colunas ausentes {ausentes}")
            return False

        print(f"[OK] {nome} | {tamanho:.2f} MiB")
        return True

    except Exception as erro:
        print(f"[ERRO] {nome}: {erro}")
        return False


def analisar_leituras(nome):
    caminho = PASTA_DATA / nome
    veiculos = set()
    total = 0
    ausentes = 0

    for bloco in pd.read_csv(
        caminho,
        usecols=["vehicle_id", "time_step"],
        dtype={"vehicle_id": "string"},
        chunksize=100000
    ):
        total += len(bloco)
        ausentes += int(
            bloco[["vehicle_id", "time_step"]]
            .isna().any(axis=1).sum()
        )
        veiculos.update(bloco["vehicle_id"].dropna())

    print(f"\nArquivo: {nome}")
    print(f"Total de leituras: {total:,}")
    print(f"Total de veículos: {len(veiculos):,}")
    print(f"Registros com identificadores ausentes: {ausentes}")

    return veiculos, total > 0 and ausentes == 0


def verificar_correspondencia(nome, ids_leituras):
    df = pd.read_csv(
        PASTA_DATA / nome,
        usecols=["vehicle_id"],
        dtype={"vehicle_id": "string"}
    )

    ids = set(df["vehicle_id"].dropna())
    duplicados = int(df["vehicle_id"].duplicated().sum())
    ausentes = int(df["vehicle_id"].isna().sum())
    sem_registro = ids_leituras - ids
    sem_leituras = ids - ids_leituras

    print(f"\nArquivo: {nome}")
    print(f"IDs duplicados: {duplicados}")
    print(f"IDs ausentes: {ausentes}")
    print(f"Veículos sem registro correspondente: {len(sem_registro)}")
    print(f"Veículos sem leituras: {len(sem_leituras)}")

    return not (
        duplicados or ausentes or sem_registro or sem_leituras
    )


def main():
    print("=" * 65)
    print("SCANIA COMPONENT X - VERIFICAÇÃO DO DATASET")
    print("=" * 65)

    verificacoes = [
        verificar_arquivo(nome, colunas)
        for nome, colunas in ARQUIVOS.items()
    ]

    print("\nCONJUNTO DE TESTE - APENAS VERIFICAÇÃO DE EXISTÊNCIA")

    for nome in ARQUIVOS_TESTE:
        existe = (PASTA_DATA / nome).is_file()
        status = "OK" if existe else "PENDENTE"
        print(f"[{status}] {nome}")

    if not all(verificacoes):
        print("\nDataset incompleto ou inválido.")
        print("Organize os arquivos CSV na pasta data.")
        return 1

    print("\n" + "=" * 65)
    print("ANÁLISE DE INTEGRIDADE")
    print("=" * 65)

    ids_treino, treino_ok = analisar_leituras(
        "train_operational_readouts.csv"
    )

    ids_validacao, validacao_ok = analisar_leituras(
        "validation_operational_readouts.csv"
    )

    sobreposicao = ids_treino & ids_validacao

    print("\nVERIFICAÇÃO DE DATA LEAKAGE")
    print(f"Veículos presentes nos dois conjuntos: {len(sobreposicao)}")

    if sobreposicao:
        print("[ALERTA] Sobreposição de veículos identificada.")
    else:
        print("[OK] Treinamento e validação possuem IDs distintos.")

    correspondencias = [
        verificar_correspondencia("train_tte.csv", ids_treino),
        verificar_correspondencia(
            "train_specifications.csv", ids_treino
        ),
        verificar_correspondencia(
            "validation_labels.csv", ids_validacao
        ),
        verificar_correspondencia(
            "validation_specifications.csv", ids_validacao
        )
    ]

    print("\n" + "=" * 65)

    if (
        treino_ok
        and validacao_ok
        and not sobreposicao
        and all(correspondencias)
    ):
        print("VERIFICAÇÕES INICIAIS CONCLUÍDAS COM SUCESSO.")
        return 0

    print("INCONSISTÊNCIAS IDENTIFICADAS. REVISÃO NECESSÁRIA.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
