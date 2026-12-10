
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import subprocess
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    precision_score
)

from inferencia_scania import (
    RAIZ,
    DATA,
    MODELO_PATH,
    BUNDLE_PATH,
    calcular_hash,
    prever_csv,
    avaliar
)

RESULTADOS = RAIZ / "resultados" / "avaliacao_final"

TESTE_READOUTS = DATA / "test_operational_readouts.csv"
TESTE_LABELS = DATA / "test_labels.csv"

HASHES_ESPERADOS = {
    TESTE_READOUTS: "81f2709cd339e0ff561f5fd3188d7f431680e32400bd788814880d7759615ba1",
    TESTE_LABELS: "60f923051d4ba1bef4c81166cf9e8ca01daf3b7a29c73016c6f48a23dcfa0223"
}


def salvar_json(caminho, dados):

    with open(caminho, "w", encoding="utf-8") as arquivo:
        json.dump(
            dados,
            arquivo,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


def verificar_artefatos():

    for caminho in [
        MODELO_PATH,
        BUNDLE_PATH,
        TESTE_READOUTS,
        TESTE_LABELS
    ]:

        if not caminho.is_file():
            raise FileNotFoundError(
                f"Arquivo obrigatorio ausente: {caminho}"
            )

    with np.load(
        BUNDLE_PATH,
        allow_pickle=False
    ) as bundle:

        matriz_custo = bundle["matriz_custo"].copy()

        hash_esperado = str(
            bundle["modelo_sha256"].item()
        )

    hash_modelo = calcular_hash(MODELO_PATH)

    if hash_modelo != hash_esperado:
        raise RuntimeError(
            "Modelo incompatível com o bundle."
        )

    if matriz_custo.shape != (5, 5):
        raise RuntimeError(
            "Matriz de custos invalida."
        )

    if not np.isfinite(matriz_custo).all():
        raise RuntimeError(
            "Matriz de custos possui valores invalidos."
        )

    return matriz_custo


def registrar_experimento():

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=RAIZ,
        text=True
    ).strip()

    manifesto = {
        "inicio_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "git_commit": commit,
        "modelo_sha256": calcular_hash(
            MODELO_PATH
        ),
        "bundle_sha256": calcular_hash(
            BUNDLE_PATH
        ),
        "script_inferencia_sha256": calcular_hash(
            RAIZ / "src" / "inferencia_scania.py"
        ),
        "script_avaliacao_sha256": calcular_hash(
            RAIZ / "src" / "avaliacao_final_scania.py"
        ),
        "status": "iniciado",
        "reajuste_permitido": False
    }

    salvar_json(
        RESULTADOS / "manifesto_teste.json",
        manifesto
    )

    return manifesto


def verificar_dataset_teste():

    for caminho, hash_esperado in HASHES_ESPERADOS.items():

        hash_atual = calcular_hash(caminho)

        if hash_atual != hash_esperado:
            raise RuntimeError(
                f"Hash incorreto: {caminho.name}"
            )

        print(f"Integridade confirmada: {caminho.name}")


def verificar_separacao(ids_teste):

    ids_treino = set(
        pd.read_csv(
            DATA / "train_tte.csv",
            usecols=["vehicle_id"]
        )["vehicle_id"]
    )

    ids_validacao = set(
        pd.read_csv(
            DATA / "validation_labels.csv",
            usecols=["vehicle_id"]
        )["vehicle_id"]
    )

    ids_teste = set(ids_teste)

    sobreposicao_treino = (
        ids_teste & ids_treino
    )

    sobreposicao_validacao = (
        ids_teste & ids_validacao
    )

    if sobreposicao_treino:
        raise RuntimeError(
            "Sobreposicao de veiculos entre treino e teste."
        )

    if sobreposicao_validacao:
        raise RuntimeError(
            "Sobreposicao de veiculos entre validacao e teste."
        )

    print("Nenhuma sobreposicao de IDs encontrada.")

    return {
        "sobreposicao_treino_teste": 0,
        "sobreposicao_validacao_teste": 0
    }


def salvar_matriz_confusao(matriz):

    matriz = np.asarray(matriz)

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=[0, 1, 2, 3, 4]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        "CNN-BiGRU - Matriz de Confusao no Teste Oficial"
    )

    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")

    fig.tight_layout()

    fig.savefig(
        RESULTADOS / "matriz_confusao_teste.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    pd.DataFrame(
        matriz,
        index=[0, 1, 2, 3, 4],
        columns=[0, 1, 2, 3, 4]
    ).to_csv(
        RESULTADOS / "matriz_confusao_teste.csv",
        index_label="classe_real"
    )


def executar_avaliacao():

    print("=" * 65)
    print("SCANIA - AVALIACAO FINAL NO TESTE OFICIAL")
    print("=" * 65)

    print("\n[1/7] Verificando modelo e bundle...")

    matriz_custo = verificar_artefatos()

    if RESULTADOS.exists():
        raise RuntimeError(
            "Ja existe um registro de avaliacao final. "
            "Uma nova execucao foi bloqueada."
        )

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=False
    )

    manifesto = registrar_experimento()

    try:

        print("\n[2/7] Verificando integridade do teste...")

        verificar_dataset_teste()

        print("\n[3/7] Executando inferencia sem retreinar...")

        previsoes = prever_csv(
            TESTE_READOUTS
        )

        if previsoes["vehicle_id"].duplicated().any():
            raise RuntimeError(
                "IDs duplicados nas previsoes."
            )

        if len(previsoes) != 5045:
            raise RuntimeError(
                f"Quantidade inesperada de veiculos: {len(previsoes)}"
            )

        colunas_probabilidades = [
            f"probabilidade_classe_{classe}"
            for classe in range(5)
        ]

        probabilidades = previsoes[
            colunas_probabilidades
        ].to_numpy()

        if not np.isfinite(probabilidades).all():
            raise RuntimeError(
                "Probabilidades invalidas."
            )

        if np.any(probabilidades < 0):
            raise RuntimeError(
                "Probabilidades negativas."
            )

        if not np.allclose(
            probabilidades.sum(axis=1),
            1.0,
            atol=1e-5
        ):
            raise RuntimeError(
                "Probabilidades nao normalizadas."
            )

        auditoria = verificar_separacao(
            previsoes["vehicle_id"]
        )

        print("Veiculos avaliados:", len(previsoes))

        previsoes.to_csv(
            RESULTADOS / "previsoes_sem_rotulos.csv",
            index=False
        )

        print("\n[4/7] Associando previsoes aos rotulos oficiais...")

        labels = pd.read_csv(
            TESTE_LABELS
        )

        if labels["vehicle_id"].duplicated().any():
            raise RuntimeError(
                "IDs duplicados nos rotulos de teste."
            )

        if not labels["class_label"].isin(
            [0, 1, 2, 3, 4]
        ).all():
            raise RuntimeError(
                "Rotulos de teste invalidos."
            )

        if set(labels["vehicle_id"]) != set(
            previsoes["vehicle_id"]
        ):
            raise RuntimeError(
                "IDs das previsoes e dos rotulos nao correspondem."
            )

        labels = labels.set_index(
            "vehicle_id"
        )

        y_real = labels.loc[
            previsoes["vehicle_id"],
            "class_label"
        ].to_numpy(dtype=np.int64)

        y_pred = previsoes[
            "classe_prevista"
        ].to_numpy(dtype=np.int64)

        decisao_esperada = np.argmin(
            probabilidades @ matriz_custo,
            axis=1
        )

        if not np.array_equal(
            y_pred,
            decisao_esperada
        ):
            raise RuntimeError(
                "Decisoes incompatíveis com a matriz de custos."
            )

        print("\n[5/7] Calculando metricas finais...")

        metricas = avaliar(
            y_real,
            y_pred,
            matriz_custo
        )

        metricas["precisao_macro"] = float(
            precision_score(
                y_real,
                y_pred,
                labels=[0, 1, 2, 3, 4],
                average="macro",
                zero_division=0
            )
        )

        metricas["precisao_risco"] = float(
            precision_score(
                y_real > 0,
                y_pred > 0,
                zero_division=0
            )
        )

        relatorio_classes = classification_report(
            y_real,
            y_pred,
            labels=[0, 1, 2, 3, 4],
            output_dict=True,
            zero_division=0
        )

        y_sem_ia = np.zeros_like(
            y_real
        )

        metricas_sem_ia = avaliar(
            y_real,
            y_sem_ia,
            matriz_custo
        )

        custo_modelo = metricas["custo_scania"]

        custo_sem_ia = metricas_sem_ia[
            "custo_scania"
        ]

        economia = custo_sem_ia - custo_modelo

        reducao_percentual = (
            economia / custo_sem_ia * 100
            if custo_sem_ia > 0
            else 0.0
        )

        verdadeiros_positivos = int(
            np.sum(
                (y_real > 0) & (y_pred > 0)
            )
        )

        verdadeiros_negativos = int(
            np.sum(
                (y_real == 0) & (y_pred == 0)
            )
        )

        falsos_positivos = int(
            np.sum(
                (y_real == 0) & (y_pred > 0)
            )
        )

        falsos_negativos = int(
            np.sum(
                (y_real > 0) & (y_pred == 0)
            )
        )

        print("\n[6/7] Salvando previsoes e evidencias...")

        previsoes["classe_real"] = y_real

        previsoes["acerto"] = (
            y_real == y_pred
        )

        previsoes["custo_modelo"] = matriz_custo[
            y_real,
            y_pred
        ]

        previsoes["custo_sem_ia"] = matriz_custo[
            y_real,
            y_sem_ia
        ]

        previsoes["economia_individual"] = (
            previsoes["custo_sem_ia"]
            - previsoes["custo_modelo"]
        )

        previsoes.to_csv(
            RESULTADOS / "previsoes_teste.csv",
            index=False
        )

        salvar_matriz_confusao(
            metricas["matriz_confusao"]
        )

        pd.DataFrame(
            relatorio_classes
        ).transpose().to_csv(
            RESULTADOS / "relatorio_classificacao.csv"
        )

        relatorio = {
            "modelo": "CNN1D_BiGRU",
            "conjunto": "teste_oficial",
            "veiculos": len(y_real),
            "modelo_retreinado": False,
            "calibracao_reajustada": False,
            "auditoria_separacao": auditoria,
            "metricas_modelo": metricas,
            "metricas_sem_ia": metricas_sem_ia,
            "comparacao_operacional": {
                "custo_sem_ia": custo_sem_ia,
                "custo_com_ia": custo_modelo,
                "economia_unidades_scania": economia,
                "reducao_percentual": reducao_percentual,
                "verdadeiros_positivos_risco": verdadeiros_positivos,
                "verdadeiros_negativos_risco": verdadeiros_negativos,
                "falsos_positivos_risco": falsos_positivos,
                "falsos_negativos_risco": falsos_negativos
            },
            "relatorio_por_classe": relatorio_classes,
            "observacoes": [
                "Modelo e calibracao congelados antes do teste.",
                "Custos expressos em unidades Scania, nao em reais.",
                "O tratamento original dos rotulos censurados foi preservado.",
                "A estrategia sem IA representa prever sempre a classe zero.",
                "Os resultados nao devem orientar novos ajustes no modelo."
            ]
        }

        salvar_json(
            RESULTADOS / "metricas_teste.json",
            relatorio
        )

        print("\n[7/7] RESULTADOS DEFINITIVOS")

        print("=" * 65)

        for chave, valor in metricas.items():

            if chave != "matriz_confusao":
                print(f"{chave}: {valor}")

        print("\nMATRIZ DE CONFUSAO")

        print(
            np.array(
                metricas["matriz_confusao"]
            )
        )

        print("\nCOMPARACAO OPERACIONAL")

        print("Custo sem IA:", custo_sem_ia)
        print("Custo com IA:", custo_modelo)
        print("Economia:", economia)

        print(
            f"Reducao percentual: "
            f"{reducao_percentual:.2f}%"
        )

        print(
            "Verdadeiros positivos:",
            verdadeiros_positivos
        )

        print(
            "Verdadeiros negativos:",
            verdadeiros_negativos
        )

        print(
            "Falsos positivos:",
            falsos_positivos
        )

        print(
            "Falsos negativos:",
            falsos_negativos
        )

        manifesto["status"] = "concluido"

        manifesto["fim_utc"] = datetime.now(
            timezone.utc
        ).isoformat()

        salvar_json(
            RESULTADOS / "manifesto_teste.json",
            manifesto
        )

        print("\nResultados salvos em:", RESULTADOS)

        print("\nAVALIACAO FINAL CONCLUIDA.")

    except Exception:

        manifesto["status"] = "interrompido"

        salvar_json(
            RESULTADOS / "manifesto_teste.json",
            manifesto
        )

        (RESULTADOS / "erro_execucao.txt").write_text(
            traceback.format_exc(),
            encoding="utf-8"
        )

        raise


if __name__ == "__main__":
    executar_avaliacao()
