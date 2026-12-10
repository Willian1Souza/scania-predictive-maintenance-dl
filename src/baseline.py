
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

    arquivo_dados = DATA / "scania_processado.npz"
    if not arquivo_dados.is_file():
        raise FileNotFoundError(
            "Execute src/preparar_labels.py antes do baseline."
        )

    with np.load(arquivo_dados) as dados:
        X_train = dados["X_train"][:, -1, :]
        y_train = dados["y_train"]
        X_val = dados["X_val"][:, -1, :]
        y_val = dados["y_val"]

    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("As quantidades de amostras e rótulos não correspondem.")

    if set(np.unique(y_train)) - set(CLASSES):
        raise ValueError("O treinamento contém rótulos fora das classes esperadas.")

    print("\nDistribuição das classes de treinamento:")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nDistribuição das classes de validação:")
    print(pd.Series(y_val).value_counts().sort_index())

    modelo = Pipeline([
        ("imputacao", SimpleImputer(strategy="median")),
        ("normalizacao", StandardScaler()),
        ("classificador", LogisticRegression(
            max_iter=1000,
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
