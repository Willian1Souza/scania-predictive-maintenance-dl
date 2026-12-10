
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    classification_report
)

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
RESULTADOS = RAIZ / "resultados" / "baseline"

SEED = 42
CLASSES = [0, 1, 2, 3, 4]

CUSTO = np.array([
    [0, 7, 8, 9, 10],
    [200, 0, 7, 8, 9],
    [300, 200, 0, 7, 8],
    [400, 300, 200, 0, 7],
    [500, 400, 300, 200, 0]
])

COLUNAS = pd.read_csv(
    DATA / "train_operational_readouts.csv",
    nrows=0
).columns.tolist()

ATRIBUTOS = [
    c for c in COLUNAS
    if c not in ["vehicle_id", "time_step"]
]

TIPOS = {
    c: "float32" for c in ATRIBUTOS
}


def preparar_treinamento():
    tte = pd.read_csv(
        DATA / "train_tte.csv"
    ).set_index("vehicle_id")

    partes = []

    for bloco in pd.read_csv(
        DATA / "train_operational_readouts.csv",
        chunksize=50000,
        dtype=TIPOS
    ):
        fim = bloco["vehicle_id"].map(
            tte["length_of_study_time_step"]
        )

        reparo = bloco["vehicle_id"].map(
            tte["in_study_repair"]
        )

        restante = fim - bloco["time_step"]

        valido = (
            restante.ge(0)
            & (
                reparo.eq(1)
                | (reparo.eq(0) & restante.gt(48))
            )
        )

        bloco["class_label"] = np.select(
            [
                reparo.eq(1) & restante.le(6),
                reparo.eq(1) & restante.le(12),
                reparo.eq(1) & restante.le(24),
                reparo.eq(1) & restante.le(48)
            ],
            [4, 3, 2, 1],
            default=0
        )

        bloco = bloco.loc[valido]

        partes.append(
            bloco.sort_values("time_step")
            .groupby(
                ["vehicle_id", "class_label"],
                sort=False
            )
            .tail(1)
        )

    treino = pd.concat(partes, ignore_index=True)

    treino = (
        treino.sort_values("time_step")
        .groupby(
            ["vehicle_id", "class_label"],
            sort=False
        )
        .tail(1)
    )

    return treino


def preparar_validacao():
    partes = []

    for bloco in pd.read_csv(
        DATA / "validation_operational_readouts.csv",
        chunksize=50000,
        dtype=TIPOS
    ):
        partes.append(
            bloco.sort_values("time_step")
            .groupby("vehicle_id", sort=False)
            .tail(1)
        )

    validacao = pd.concat(partes, ignore_index=True)

    validacao = (
        validacao.sort_values("time_step")
        .groupby("vehicle_id", sort=False)
        .tail(1)
    )

    labels = pd.read_csv(
        DATA / "validation_labels.csv"
    )

    return validacao.merge(
        labels,
        on="vehicle_id",
        validate="one_to_one"
    )


def avaliar(nome, y_real, y_pred):
    matriz = confusion_matrix(
        y_real, y_pred, labels=CLASSES
    )

    custo = int(np.sum(matriz * CUSTO))

    resultado = {
        "Modelo": nome,
        "Custo Scania": custo,
        "Acuracia": accuracy_score(y_real, y_pred),
        "F1 Macro": f1_score(
            y_real, y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),
        "Recall Risco": recall_score(
            y_real > 0,
            y_pred > 0,
            zero_division=0
        ),
        "Recall Classe 4": recall_score(
            y_real == 4,
            y_pred == 4,
            zero_division=0
        ),
        "Taxa Falsos Positivos": (
            matriz[0, 1:].sum() / matriz[0].sum()
        )
    }

    print(f"\n{nome}")
    print(f"Custo Scania: {custo:,}")
    print(matriz)

    return resultado


def main():
    RESULTADOS.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("SCANIA COMPONENT X - BASELINE")
    print("=" * 65)

    print("\nPreparando dados de treinamento...")
    treino = preparar_treinamento()

    print("\nDistribuição das classes de treinamento:")
    print(treino["class_label"].value_counts().sort_index())

    print("\nPreparando dados de validação...")
    validacao = preparar_validacao()

    assert not set(treino["vehicle_id"]) & set(
        validacao["vehicle_id"]
    )

    X_train = treino[ATRIBUTOS]
    y_train = treino["class_label"].to_numpy()

    X_val = validacao[ATRIBUTOS]
    y_val = validacao["class_label"].to_numpy()

    modelo = Pipeline([
        ("imputacao", SimpleImputer(strategy="median")),
        ("normalizacao", StandardScaler()),
        ("classificador", LogisticRegression(
            max_iter=300,
            random_state=SEED
        ))
    ])

    print("\nTreinando regressão logística...")
    modelo.fit(X_train, y_train)

    predicoes = modelo.predict(X_val)

    probabilidades = modelo.predict_proba(X_val)

    probabilidades_completas = np.zeros(
        (len(X_val), 5)
    )

    probabilidades_completas[
        :, modelo.classes_.astype(int)
    ] = probabilidades

    predicoes_custo = np.argmin(
        probabilidades_completas @ CUSTO,
        axis=1
    )

    resultados = [
        avaliar(
            "Sempre classe 0",
            y_val,
            np.zeros_like(y_val)
        ),
        avaliar(
            "Sempre classe 4",
            y_val,
            np.full_like(y_val, 4)
        ),
        avaliar(
            "Regressao Logistica",
            y_val,
            predicoes
        ),
        avaliar(
            "Regressao Logistica + Custo",
            y_val,
            predicoes_custo
        )
    ]

    tabela = pd.DataFrame(resultados)

    print("\n" + "=" * 65)
    print("COMPARAÇÃO DOS MODELOS")
    print("=" * 65)

    print(tabela.round(4).to_string(index=False))

    print("\nRelatório - Regressão Logística + Custo")

    print(classification_report(
        y_val,
        predicoes_custo,
        labels=CLASSES,
        digits=4,
        zero_division=0
    ))

    tabela.to_csv(
        RESULTADOS / "comparacao_baseline.csv",
        index=False
    )

    print("\nBASELINE CONCLUÍDO.")
    print("Nenhum arquivo de teste foi acessado.")


if __name__ == "__main__":
    main()
