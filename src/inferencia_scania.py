
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score
)

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
MODELS = RAIZ / "models"
RESULTADOS = RAIZ / "resultados" / "inferencia"

MODELO_PATH = MODELS / "melhor_modelo_scania.keras"
BUNDLE_PATH = MODELS / "bundle_inferencia.npz"

SEED = 42
SEQ_LEN = 15

CUSTO = np.array([
    [0, 7, 8, 9, 10],
    [200, 0, 7, 8, 9],
    [300, 200, 0, 7, 8],
    [400, 300, 200, 0, 7],
    [500, 400, 300, 200, 0]
], dtype=np.float64)

CLASSES = {
    0: "Operacao normal",
    1: "Alerta preventivo",
    2: "Alerta moderado",
    3: "Alerta avancado",
    4: "Maior urgencia"
}


def calcular_hash(caminho):
    sha256 = hashlib.sha256()

    with open(caminho, "rb") as arquivo:
        for bloco in iter(
            lambda: arquivo.read(1024 * 1024), b""
        ):
            sha256.update(bloco)

    return sha256.hexdigest()


def extrair_tensores(
    caminho_csv,
    seq_len=SEQ_LEN,
    colunas_esperadas=None
):
    df = pd.read_csv(
        caminho_csv,
        engine="pyarrow"
    )

    if not {"vehicle_id", "time_step"}.issubset(df.columns):
        raise ValueError("Identificadores obrigatorios ausentes.")

    if df[["vehicle_id", "time_step"]].isna().any().any():
        raise ValueError("Identificadores com valores ausentes.")

    if df.duplicated(["vehicle_id", "time_step"]).any():
        raise ValueError("Leituras temporais duplicadas.")

    feature_cols = [
        c for c in df.columns
        if c != "vehicle_id"
    ]

    if colunas_esperadas is not None:
        colunas_esperadas = list(colunas_esperadas)

        if set(feature_cols) != set(colunas_esperadas):
            raise ValueError("Atributos incompatíveis com o modelo.")

        feature_cols = colunas_esperadas

    df[feature_cols] = df[feature_cols].astype(np.float32)

    fora_de_ordem = (
        df.groupby("vehicle_id", sort=False)["time_step"]
        .diff()
        .lt(0)
        .any()
    )

    if fora_de_ordem:
        df = df.sort_values(
            ["vehicle_id", "time_step"],
            kind="stable"
        )

    df_tail = (
        df.groupby("vehicle_id", sort=False)
        .tail(seq_len)
        .copy()
    )

    del df
    gc.collect()

    df_tail[feature_cols] = (
        df_tail.groupby(
            "vehicle_id",
            sort=False
        )[feature_cols]
        .ffill()
        .fillna(0.0)
    )

    grupos = df_tail.groupby("vehicle_id", sort=False)

    n_veiculos = len(grupos)
    n_features = len(feature_cols)

    X = np.zeros(
        (n_veiculos, seq_len, n_features),
        dtype=np.float32
    )

    ids = np.zeros(n_veiculos, dtype=np.int32)

    ultimos_tempos = np.zeros(
        n_veiculos,
        dtype=np.float32
    )

    for idx, (vid, grupo) in enumerate(grupos):

        valores = grupo[feature_cols].to_numpy(
            dtype=np.float32
        )

        X[idx, -len(valores):, :] = valores

        ids[idx] = vid

        ultimos_tempos[idx] = grupo["time_step"].iloc[-1]

    deltas = np.diff(
        X,
        axis=1,
        prepend=X[:, :1, :]
    )

    X_eng = np.concatenate(
        [X, deltas],
        axis=2
    )

    return ids, X_eng, ultimos_tempos, feature_cols


def reconstruir_rotulos(ids, ultimos_tempos):

    tte = pd.read_csv(
        DATA / "train_tte.csv"
    ).set_index("vehicle_id")

    registros = tte.loc[ids]

    reparo = (
        registros["in_study_repair"].to_numpy() == 1
    )

    rul = (
        registros["length_of_study_time_step"].to_numpy()
        - ultimos_tempos
    )

    if np.any(reparo & (rul < 0)):
        raise ValueError("RUL negativo encontrado.")

    y = np.select(
        [
            reparo & (rul <= 6),
            reparo & (rul <= 12),
            reparo & (rul <= 24),
            reparo & (rul <= 48)
        ],
        [4, 3, 2, 1],
        default=0
    )

    return y.astype(np.int64)


def ajustar_normalizacao(X):

    n_features = X.shape[-1]

    X_2d = X.reshape(-1, n_features)

    mediana = np.median(X_2d, axis=0)

    q75, q25 = np.percentile(
        X_2d,
        [75, 25],
        axis=0
    )

    iqr = q75 - q25

    zeros = iqr == 0

    if np.any(zeros):
        iqr[zeros] = np.std(
            X_2d,
            axis=0
        )[zeros]

    iqr[iqr == 0] = 1.0

    if not np.isfinite(mediana).all():
        raise ValueError("Mediana invalida.")

    if not np.isfinite(iqr).all():
        raise ValueError("IQR invalido.")

    return mediana, iqr


def normalizar(X, mediana, iqr):

    shape_original = X.shape

    X_2d = X.reshape(
        -1,
        shape_original[-1]
    )

    X_norm = np.clip(
        (X_2d - mediana) / iqr,
        -10.0,
        10.0
    )

    return X_norm.reshape(shape_original)


def aplicar_calibracao(
    probabilidades,
    temperatura,
    razao_prior
):

    logits = np.log(
        np.clip(
            probabilidades,
            1e-7,
            1.0
        )
    )

    escalado = (
        logits / temperatura
        + np.log(razao_prior)
    )

    escalado -= np.max(
        escalado,
        axis=1,
        keepdims=True
    )

    exponenciais = np.exp(escalado)

    return exponenciais / exponenciais.sum(
        axis=1,
        keepdims=True
    )


def ajustar_calibracao(
    probabilidades,
    y_train,
    y_val
):

    meio = len(y_val) // 2

    prior_treino = (
        np.bincount(y_train, minlength=5)
        / len(y_train)
    )

    prior_calibracao = (
        np.bincount(
            y_val[:meio],
            minlength=5
        ) + 1.0
    ) / (meio + 5.0)

    razao_prior = (
        prior_calibracao
        / np.clip(
            prior_treino,
            1e-6,
            1.0
        )
    )

    logits = np.log(
        np.clip(
            probabilidades[:meio],
            1e-7,
            1.0
        )
    )

    def perda_nll(params):

        temperatura = params[0]

        escalado = (
            logits / temperatura
            + np.log(razao_prior)
        )

        escalado -= np.max(
            escalado,
            axis=1,
            keepdims=True
        )

        p = (
            np.exp(escalado)
            / np.sum(
                np.exp(escalado),
                axis=1,
                keepdims=True
            )
        )

        corretas = p[
            np.arange(meio),
            y_val[:meio]
        ]

        return -np.mean(
            np.log(
                np.clip(
                    corretas,
                    1e-7,
                    1.0
                )
            )
        )

    resultado = minimize(
        perda_nll,
        x0=[1.0],
        bounds=[(0.2, 5.0)],
        method="L-BFGS-B"
    )

    if not resultado.success:
        raise RuntimeError(
            f"Falha na calibracao: {resultado.message}"
        )

    temperatura = float(resultado.x[0])

    return (
        temperatura,
        razao_prior,
        prior_treino,
        prior_calibracao
    )


def decidir_classes(probabilidades, matriz_custo=CUSTO):

    custos_esperados = (
        probabilidades @ matriz_custo
    )

    predicoes = np.argmin(
        custos_esperados,
        axis=1
    )

    return predicoes, custos_esperados


def avaliar(y_real, y_pred, matriz_custo=CUSTO):

    cm = confusion_matrix(
        y_real,
        y_pred,
        labels=[0, 1, 2, 3, 4]
    )

    fpr = (
        cm[0, 1:].sum() / cm[0].sum()
        if cm[0].sum() > 0
        else 0.0
    )

    return {
        "veiculos": int(len(y_real)),
        "custo_scania": int(np.sum(cm * matriz_custo)),
        "acuracia": float(
            accuracy_score(y_real, y_pred)
        ),
        "f1_macro": float(
            f1_score(
                y_real,
                y_pred,
                labels=[0, 1, 2, 3, 4],
                average="macro",
                zero_division=0
            )
        ),
        "recall_risco": float(
            recall_score(
                y_real > 0,
                y_pred > 0,
                zero_division=0
            )
        ),
        "recall_classe_4": float(
            recall_score(
                y_real == 4,
                y_pred == 4,
                zero_division=0
            )
        ),
        "taxa_falsos_positivos": float(fpr),
        "matriz_confusao": cm.tolist()
    }


def carregar_bundle():

    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            "Bundle de inferencia ainda nao gerado."
        )

    with np.load(
        BUNDLE_PATH,
        allow_pickle=False
    ) as dados:

        bundle = {
            chave: dados[chave].copy()
            for chave in dados.files
        }

    if calcular_hash(MODELO_PATH) != str(
        bundle["modelo_sha256"].item()
    ):
        raise ValueError(
            "O modelo nao corresponde ao bundle salvo."
        )

    modelo = tf.keras.models.load_model(
        MODELO_PATH,
        compile=False
    )

    return modelo, bundle


def prever_csv(caminho_csv):

    modelo, bundle = carregar_bundle()

    ids, X, _, _ = extrair_tensores(
        caminho_csv,
        seq_len=int(bundle["seq_len"].item()),
        colunas_esperadas=bundle["feature_cols"]
    )

    X_norm = normalizar(
        X,
        bundle["mediana"],
        bundle["iqr"]
    )

    probabilidades = modelo.predict(
        X_norm,
        verbose=0
    )

    probabilidades = aplicar_calibracao(
        probabilidades,
        float(bundle["temperatura"].item()),
        bundle["razao_prior"]
    )

    predicoes, custos = decidir_classes(
        probabilidades,
        bundle["matriz_custo"]
    )

    resultado = pd.DataFrame({
        "vehicle_id": ids,
        "classe_prevista": predicoes,
        "classificacao": [
            CLASSES[int(c)]
            for c in predicoes
        ],
        "custo_esperado": custos[
            np.arange(len(predicoes)),
            predicoes
        ]
    })

    for classe in range(5):
        resultado[f"probabilidade_classe_{classe}"] = (
            probabilidades[:, classe]
        )

    return resultado


def main():

    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("SCANIA - RECONSTRUCAO DO BUNDLE DE INFERENCIA")
    print("=" * 65)

    print("\n[1/6] Processando dados de treinamento...")

    train_ids, X_train, train_ts, feature_cols = (
        extrair_tensores(
            DATA / "train_operational_readouts.csv"
        )
    )

    y_train = reconstruir_rotulos(
        train_ids,
        train_ts
    )

    print("Shape treinamento:", X_train.shape)

    print(
        "Distribuicao:",
        np.bincount(y_train, minlength=5)
    )

    print("\n[2/6] Reconstruindo normalizacao robusta...")

    mediana, iqr = ajustar_normalizacao(
        X_train
    )

    del X_train
    gc.collect()

    print("Normalizacao reconstruida.")

    print("\n[3/6] Processando dados de validacao...")

    val_ids, X_val, _, _ = extrair_tensores(
        DATA / "validation_operational_readouts.csv",
        colunas_esperadas=feature_cols
    )

    labels = pd.read_csv(
        DATA / "validation_labels.csv"
    ).set_index("vehicle_id")

    y_val = labels.loc[
        val_ids,
        "class_label"
    ].to_numpy(dtype=np.int64)

    X_val_norm = normalizar(
        X_val,
        mediana,
        iqr
    )

    del X_val
    gc.collect()

    print("Shape validacao:", X_val_norm.shape)

    print("\n[4/6] Carregando modelo treinado...")

    modelo = tf.keras.models.load_model(
        MODELO_PATH,
        compile=False
    )

    if tuple(modelo.input_shape[1:]) != tuple(
        X_val_norm.shape[1:]
    ):
        raise ValueError(
            "Dimensoes incompatíveis com o modelo."
        )

    print("Modelo:", modelo.name)

    probabilidades = modelo.predict(
        X_val_norm,
        verbose=1
    )

    print("\n[5/6] Reconstruindo calibracao...")

    (
        temperatura,
        razao_prior,
        prior_treino,
        prior_calibracao
    ) = ajustar_calibracao(
        probabilidades,
        y_train,
        y_val
    )

    probabilidades_calibradas = aplicar_calibracao(
        probabilidades,
        temperatura,
        razao_prior
    )

    predicoes, _ = decidir_classes(
        probabilidades_calibradas
    )

    metricas = avaliar(
        y_val,
        predicoes
    )

    meio = len(y_val) // 2

    metricas_segunda_metade = avaliar(
        y_val[meio:],
        predicoes[meio:]
    )

    print("\nTemperatura:", temperatura)

    print("\nMETRICAS NA VALIDACAO COMPLETA")

    for chave, valor in metricas.items():
        if chave != "matriz_confusao":
            print(f"{chave}: {valor}")

    print("\nMatriz de confusao:")

    print(
        np.array(metricas["matriz_confusao"])
    )

    print("\nMETRICAS NA SEGUNDA METADE DA VALIDACAO")

    for chave, valor in metricas_segunda_metade.items():
        if chave != "matriz_confusao":
            print(f"{chave}: {valor}")

    custo_referencia = 36666

    diferenca = (
        metricas["custo_scania"]
        - custo_referencia
    )

    print("\nCusto original:", custo_referencia)
    print("Diferenca de custo:", diferenca)

    print("\n[6/6] Salvando bundle de inferencia...")

    modelo_hash = calcular_hash(MODELO_PATH)

    np.savez_compressed(
        BUNDLE_PATH,
        mediana=mediana,
        iqr=iqr,
        temperatura=temperatura,
        razao_prior=razao_prior,
        prior_treino=prior_treino,
        prior_calibracao=prior_calibracao,
        feature_cols=np.array(
            feature_cols,
            dtype=str
        ),
        seq_len=SEQ_LEN,
        matriz_custo=CUSTO,
        modelo_sha256=modelo_hash
    )

    relatorio = {
        "modelo": modelo.name,
        "modelo_sha256": modelo_hash,
        "temperatura": temperatura,
        "custo_original": custo_referencia,
        "diferenca_custo": diferenca,
        "validacao_completa": metricas,
        "validacao_segunda_metade": (
            metricas_segunda_metade
        ),
        "teste_executado": False,
        "observacao": (
            "Reconstrucao do pipeline original. "
            "A segunda metade nao foi usada na calibracao, "
            "mas participou da validacao durante o treinamento. "
            "O tratamento original de censura foi preservado."
        )
    }

    with open(
        RESULTADOS / "reconstrucao_bundle.json",
        "w",
        encoding="utf-8"
    ) as arquivo:

        json.dump(
            relatorio,
            arquivo,
            indent=4,
            ensure_ascii=False
        )

    print("\nBundle salvo em:", BUNDLE_PATH)

    print(
        "Relatorio salvo em:",
        RESULTADOS / "reconstrucao_bundle.json"
    )

    print("\nNenhum dado de teste foi utilizado.")

    if diferenca == 0:
        print("Custo original reproduzido.")
    else:
        print(
            "ATENCAO: divergencia na reproducao. "
            "Investigar antes do teste final."
        )

    print("\nPROCESSAMENTO CONCLUIDO.")


if __name__ == "__main__":
    main()
