import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, recall_score

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
MODELS = RAIZ / "models"
RESULTADOS = RAIZ / "resultados"
CLASSES = [0, 1, 2, 3, 4]
CUSTO = np.array([
    [0, 7, 8, 9, 10],
    [200, 0, 7, 8, 9],
    [300, 200, 0, 7, 8],
    [400, 300, 200, 0, 7],
    [500, 400, 300, 200, 0],
])


def avaliar(nome, y_real, y_pred):
    matriz = confusion_matrix(y_real, y_pred, labels=CLASSES)
    return {
        "Modelo": nome,
        "Custo Scania": int(np.sum(matriz * CUSTO)),
        "F1 Macro": f1_score(
            y_real,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),
        "Recall Risco": recall_score(
            y_real > 0, y_pred > 0, zero_division=0
        ),
        "Recall Classe 4": recall_score(
            y_real == 4, y_pred == 4, zero_division=0
        ),
        "Taxa Falsos Positivos": (
            matriz[0, 1:].sum() / matriz[0].sum()
        ),
    }


def main():
    with np.load(DATA / "scania_processado.npz") as dados:
        X_val = dados["X_val"]
        y_val = dados["y_val"]

    n_val, seq_len, n_features = X_val.shape

    with np.load(MODELS / "scaler_params.npz") as scaler:
        mean = scaler["mean_"]
        scale = scaler["scale_"]

    X_val_norm = (
        (X_val.reshape(-1, n_features) - mean) / scale
    ).reshape(n_val, seq_len, n_features)
    cnn_gru = tf.keras.models.load_model(
        MODELS / "modelo_scania_cnn_gru.keras"
    )
    probabilities = cnn_gru.predict(X_val_norm, verbose=0)

    rows = [
        avaliar(
            "CNN-GRU (argmax)",
            y_val,
            np.argmax(probabilities, axis=1),
        ),
        avaliar(
            "CNN-GRU (decisão sensível a custo)",
            y_val,
            np.argmin(probabilities @ CUSTO, axis=1),
        ),
    ]

    deltas_val = np.diff(
        X_val, axis=1, prepend=X_val[:, :1, :]
    )
    X_val_final = np.concatenate([X_val, deltas_val], axis=2)
    final_features = X_val_final.shape[-1]

    with np.load(MODELS / "scaler_params_final.npz") as scaler:
        final_mean = scaler["mean_"]
        final_scale = scaler["scale_"]

    X_val_final_norm = (
        (X_val_final.reshape(-1, final_features) - final_mean)
        / final_scale
    ).reshape(n_val, seq_len, final_features)
    final_model = tf.keras.models.load_model(
        MODELS / "modelo_final_scania.keras"
    )
    final_probabilities = final_model.predict(
        X_val_final_norm, verbose=0
    )
    rows.append(
        avaliar(
            "CNN-GRU + deltas (decisão sensível a custo)",
            y_val,
            np.argmin(final_probabilities @ CUSTO, axis=1),
        )
    )

    baseline = pd.read_csv(
        RESULTADOS / "baseline" / "comparacao_baseline.csv"
    )
    baseline = baseline[
        ["Modelo", "Custo Scania", "F1 Macro", "Recall Risco",
         "Recall Classe 4", "Taxa Falsos Positivos"]
    ]

    advanced = pd.read_csv(
        RESULTADOS / "otimizacao_dl" / "comparativo_arquiteturas.csv"
    ).rename(columns={"Recall Risco (>0)": "Recall Risco"})
    advanced = advanced[
        ["Modelo", "Custo Scania", "F1 Macro", "Recall Risco",
         "Recall Classe 4", "Taxa Falsos Positivos"]
    ]

    comparison = pd.concat(
        [baseline, pd.DataFrame(rows), advanced],
        ignore_index=True,
    )
    comparison.to_csv(
        RESULTADOS / "comparativo_modelos.csv",
        index=False,
    )
    print(comparison.round(4).to_string(index=False))
    print(f"\nResultados consolidados em {RESULTADOS / 'comparativo_modelos.csv'}")


if __name__ == "__main__":
    main()
