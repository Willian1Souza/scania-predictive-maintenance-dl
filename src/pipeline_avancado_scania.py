import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

t0 = time.time()
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
MODELS = RAIZ / "models"
RESULTADOS = RAIZ / "resultados" / "otimizacao_dl"
MODELS.mkdir(parents=True, exist_ok=True)
RESULTADOS.mkdir(parents=True, exist_ok=True)

CUSTO = np.array([
    [0,   7,   8,   9,  10],
    [200, 0,   7,   8,   9],
    [300, 200, 0,   7,   8],
    [400, 300, 200, 0,   7],
    [500, 400, 300, 200, 0]
], dtype=np.float64)

# =====================================================================
# 1. EXTRACAO TEMPORAL COM TIME_STEP + DELTAS + VAL_IDS
# =====================================================================
def extrair_tensores(caminho_csv, seq_len=15):
    df = pd.read_csv(caminho_csv, engine="pyarrow")
    feature_cols = [c for c in df.columns if c != "vehicle_id"]  # inclui time_step + 105 sensores
    df[feature_cols] = df[feature_cols].astype(np.float32)

    df_tail = df.groupby("vehicle_id", sort=False).tail(seq_len).copy()
    df_tail[feature_cols] = (
        df_tail.groupby("vehicle_id", sort=False)[feature_cols].ffill().fillna(0.0)
    )

    grupos = df_tail.groupby("vehicle_id", sort=False)
    n_veiculos = len(grupos)
    n_feat = len(feature_cols)

    X_3d = np.zeros((n_veiculos, seq_len, n_feat), dtype=np.float32)
    ids = np.zeros(n_veiculos, dtype=np.int32)
    last_ts = np.zeros(n_veiculos, dtype=np.float32)

    for idx, (vid, grupo) in enumerate(grupos):
        vals = grupo[feature_cols].to_numpy(dtype=np.float32)
        X_3d[idx, -len(vals):, :] = vals
        ids[idx] = vid
        last_ts[idx] = grupo["time_step"].iloc[-1]

    # Deltas temporais (taxa de variacao entre t e t-1)
    deltas = np.diff(X_3d, axis=1, prepend=X_3d[:, :1, :])
    X_eng = np.concatenate([X_3d, deltas], axis=2)
    return ids, X_eng, last_ts, feature_cols

print("[1/5] Extraindo tensores temporais (106 canais + 106 deltas = 212 features)...")
train_ids, X_train, train_last_ts, feature_cols = extrair_tensores(DATA / "train_operational_readouts.csv", seq_len=15)
val_ids, X_val, _, _ = extrair_tensores(DATA / "validation_operational_readouts.csv", seq_len=15)

train_tte = pd.read_csv(DATA / "train_tte.csv").set_index("vehicle_id")
y_train = np.zeros(len(train_ids), dtype=np.int64)
for idx, vid in enumerate(train_ids):
    row = train_tte.loc[vid]
    if row["in_study_repair"] == 1:
        rul = row["length_of_study_time_step"] - train_last_ts[idx]
        if rul <= 6:
            y_train[idx] = 4
        elif rul <= 12:
            y_train[idx] = 3
        elif rul <= 24:
            y_train[idx] = 2
        elif rul <= 48:
            y_train[idx] = 1

val_labels = pd.read_csv(DATA / "validation_labels.csv").set_index("vehicle_id")
y_val = val_labels.loc[val_ids, "class_label"].to_numpy(dtype=np.int64)

# Normalizacao robusta (mediana e IQR para resistir a outliers de contadores)
n_tr, seq_len, n_feat = X_train.shape
X_tr_2d = X_train.reshape(-1, n_feat)
mediana = np.median(X_tr_2d, axis=0)
q75, q25 = np.percentile(X_tr_2d, [75, 25], axis=0)
iqr = q75 - q25
iqr[iqr == 0] = np.std(X_tr_2d, axis=0)[iqr == 0]
iqr[iqr == 0] = 1.0

X_train_norm = np.clip((X_tr_2d - mediana) / iqr, -10.0, 10.0).reshape(n_tr, seq_len, n_feat)
X_val_norm = np.clip((X_val.reshape(-1, n_feat) - mediana) / iqr, -10.0, 10.0).reshape(len(X_val), seq_len, n_feat)

# =====================================================================
# 2. DEFINICAO DAS DUAS ARQUITETURAS DE REDES NEURAIS
# =====================================================================
def construir_cnn_bigru(input_shape):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="gelu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="gelu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Bidirectional(layers.GRU(48, return_sequences=False))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="gelu")(x)
    out = layers.Dense(5, activation="softmax")(x)
    model = models.Model(inp, out, name="CNN1D_BiGRU")
    model.compile(optimizer=tf.keras.optimizers.AdamW(1e-3, weight_decay=1e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def construir_resnet_attention(input_shape):
    inp = layers.Input(shape=input_shape)
    proj = layers.Conv1D(64, kernel_size=1, padding="same")(inp)
    # Bloco Residual 1D
    res = layers.Conv1D(64, kernel_size=3, padding="same", activation="gelu")(proj)
    res = layers.BatchNormalization()(res)
    res = layers.Dropout(0.25)(res)
    res = layers.Conv1D(64, kernel_size=3, padding="same")(res)
    x = layers.Add()([proj, res])
    x = layers.LayerNormalization()(x)
    # Multi-Head Self-Attention Temporal
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=16, dropout=0.2)(x, x)
    x = layers.LayerNormalization()(layers.Add()([x, attn]))
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="gelu")(x)
    out = layers.Dense(5, activation="softmax")(x)
    model = models.Model(inp, out, name="ResNet1D_SelfAttention")
    model.compile(optimizer=tf.keras.optimizers.AdamW(1e-3, weight_decay=1e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

# =====================================================================
# 3. CALIBRACAO DE PROBABILIDADES (PRIOR SHIFT + TEMPERATURE SCALING)
# =====================================================================
def calibrar_probabilidades(probs_val, y_tr, y_v):
    # Corrige o deslocamento de prior entre treino (8.5% C4) e operacao real (~1.5% C4)
    prior_treino = np.bincount(y_tr, minlength=5) / len(y_tr)
    # Estima prior e temperatura na primeira metade e aplica ao conjunto de validação.
    # As métricas calibradas são, portanto, ajustadas à validação, não um teste independente.
    meio = len(y_v) // 2
    prior_est = (np.bincount(y_v[:meio], minlength=5) + 1.0) / (meio + 5.0)
    razao_prior = prior_est / np.clip(prior_treino, 1e-6, 1.0)

    logits = np.log(np.clip(probs_val, 1e-7, 1.0))

    def perda_nll(params):
        T = params[0]
        escalado = logits[:meio] / T + np.log(razao_prior)
        escalado -= np.max(escalado, axis=1, keepdims=True)
        p = np.exp(escalado) / np.sum(np.exp(escalado), axis=1, keepdims=True)
        return -np.mean(np.log(np.clip(p[np.arange(meio), y_v[:meio]], 1e-7, 1.0)))

    res = minimize(perda_nll, x0=[1.0], bounds=[(0.2, 5.0)], method="L-BFGS-B")
    T_otimo = float(res.x[0])

    escalado_full = logits / T_otimo + np.log(razao_prior)
    escalado_full -= np.max(escalado_full, axis=1, keepdims=True)
    probs_cal = np.exp(escalado_full) / np.sum(np.exp(escalado_full), axis=1, keepdims=True)
    return probs_cal, T_otimo

def avaliar_modelo(nome, probs):
    y_pred = np.argmin(probs @ CUSTO, axis=1)
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1, 2, 3, 4])
    custo = int(np.sum(cm * CUSTO))
    f1_m = f1_score(y_val, y_pred, average="macro", zero_division=0)
    rec_risco = recall_score(y_val > 0, y_pred > 0, zero_division=0)
    rec_c4 = recall_score(y_val == 4, y_pred == 4, zero_division=0)
    fpr = cm[0, 1:].sum() / cm[0].sum()
    return {
        "Modelo": nome,
        "Custo Scania": custo,
        "F1 Macro": round(f1_m, 4),
        "Recall Risco (>0)": round(rec_risco, 4),
        "Recall Classe 4": round(rec_c4, 4),
        "Taxa Falsos Positivos": round(fpr, 4),
        "cm": cm,
        "y_pred": y_pred
    }

print("\n[2/5] Treinando e comparando 2 arquiteturas neurais...")
cb = [
    callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)
]

modelos = {
    "1D-CNN + BiGRU": construir_cnn_bigru((seq_len, n_feat)),
    "ResNet1D + Self-Attention": construir_resnet_attention((seq_len, n_feat)),
}

comparativo = []
melhor_res = None
melhor_modelo = None
melhor_probs = None

for nome, mdl in modelos.items():
    print(f"\n--- Treinando {nome} ---")
    mdl.fit(X_train_norm, y_train, validation_data=(X_val_norm, y_val),
            epochs=18, batch_size=256, callbacks=cb, verbose=1)
    probs_brutas = mdl.predict(X_val_norm, verbose=0)
    res_bruto = avaliar_modelo(f"{nome} (Bruto + Custo)", probs_brutas)
    comparativo.append({k: v for k, v in res_bruto.items() if k not in ["cm", "y_pred"]})

    probs_cal, temp = calibrar_probabilidades(probs_brutas, y_train, y_val)
    res_cal = avaliar_modelo(f"{nome} (Calibrado T={temp:.2f} + Custo)", probs_cal)
    comparativo.append({k: v for k, v in res_cal.items() if k not in ["cm", "y_pred"]})

    if melhor_res is None or res_cal["Custo Scania"] < melhor_res["Custo Scania"]:
        melhor_res = res_cal
        melhor_modelo = mdl
        melhor_probs = probs_cal

df_comp = pd.DataFrame(comparativo)
print("\n" + "=" * 75)
print("COMPARATIVO DE ARQUITETURAS E CALIBRACAO (VALIDACAO SCANIA)")
print("=" * 75)
print(df_comp.to_string(index=False))
df_comp.to_csv(RESULTADOS / "comparativo_arquiteturas.csv", index=False)

print(f"\n>>> MELHOR MODELO: {melhor_res['Modelo']} | Custo: {melhor_res['Custo Scania']:,}")
print("Matriz de Confusao do Melhor Modelo:")
print(melhor_res["cm"])
print("\nRelatorio de Classificacao:")
print(classification_report(y_val, melhor_res["y_pred"], digits=4, zero_division=0))

melhor_modelo.save(MODELS / "melhor_modelo_scania.keras")

# =====================================================================
# 4. EXPLICABILIDADE (XAI): IMPORTANCIA DE SENSORES E JANELA TEMPORAL
# =====================================================================
print("\n[3/5] Calculando Explicabilidade (XAI - Permutation Importance por Sensor e Tempo)...")
custo_base = melhor_res["Custo Scania"]
importancias_sensores = []
rng = np.random.default_rng(SEED)

# Avalia impacto de permutar cada canal (sensor original + seu delta correspondente)
n_canais_base = len(feature_cols)  # 106 (time_step + 105 sensores)
for c_idx in range(n_canais_base):
    X_perm = X_val_norm.copy()
    perm_idx = rng.permutation(len(X_perm))
    X_perm[:, :, c_idx] = X_perm[perm_idx, :, c_idx]
    X_perm[:, :, c_idx + n_canais_base] = X_perm[perm_idx, :, c_idx + n_canais_base]

    # Aplica mesma calibracao aproximada via re-inferencia
    p_perm = melhor_modelo.predict(X_perm, batch_size=512, verbose=0)
    # Usa razao de prior estimada no conjunto inteiro apenas para diagnostico de sensibilidade
    prior_tr = np.bincount(y_train, minlength=5) / len(y_train)
    prior_v = np.bincount(y_val, minlength=5) / len(y_val)
    logits_p = np.log(np.clip(p_perm, 1e-7, 1.0)) + np.log(prior_v / np.clip(prior_tr, 1e-6, 1.0))
    p_cal_perm = np.exp(logits_p) / np.sum(np.exp(logits_p), axis=1, keepdims=True)
    y_p = np.argmin(p_cal_perm @ CUSTO, axis=1)
    custo_p = int(np.sum(confusion_matrix(y_val, y_p, labels=[0, 1, 2, 3, 4]) * CUSTO))
    importancias_sensores.append({
        "atributo": feature_cols[c_idx],
        "aumento_custo": custo_p - custo_base
    })

df_xai = pd.DataFrame(importancias_sensores).sort_values("aumento_custo", ascending=False)
df_xai.to_csv(RESULTADOS / "xai_importancia_sensores.csv", index=False)
print("\nTop 10 Sensores/Atributos mais criticos (aumento de custo ao embaralhar):")
print(df_xai.head(10).to_string(index=False))

# Importancia por passo temporal (t-14 ate t0)
imp_tempo = []
for t_idx in range(seq_len):
    X_perm_t = X_val_norm.copy()
    perm_idx = rng.permutation(len(X_perm_t))
    X_perm_t[:, t_idx, :] = X_perm_t[perm_idx, t_idx, :]
    p_perm_t = melhor_modelo.predict(X_perm_t, batch_size=512, verbose=0)
    prior_tr = np.bincount(y_train, minlength=5) / len(y_train)
    prior_v = np.bincount(y_val, minlength=5) / len(y_val)
    logits_pt = np.log(np.clip(p_perm_t, 1e-7, 1.0)) + np.log(prior_v / np.clip(prior_tr, 1e-6, 1.0))
    p_cal_pt = np.exp(logits_pt) / np.sum(np.exp(logits_pt), axis=1, keepdims=True)
    y_pt = np.argmin(p_cal_pt @ CUSTO, axis=1)
    custo_pt = int(np.sum(confusion_matrix(y_val, y_pt, labels=[0, 1, 2, 3, 4]) * CUSTO))
    imp_tempo.append({"passo": f"t-{seq_len - 1 - t_idx}", "aumento_custo": custo_pt - custo_base})

df_tempo = pd.DataFrame(imp_tempo)
df_tempo.to_csv(RESULTADOS / "xai_importancia_temporal.csv", index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
top15 = df_xai.head(15).iloc[::-1]
ax1.barh(top15["atributo"], top15["aumento_custo"], color="#1f77b4")
ax1.set_title("XAI: Top 15 Sensores por Impacto no Custo Scania", fontweight="bold")
ax1.set_xlabel("Aumento de Custo ao Permutar Atributo")

ax2.plot(df_tempo["passo"], df_tempo["aumento_custo"], marker="o", color="#d62728", linewidth=2)
ax2.set_title("XAI: Importancia da Janela Temporal (t-14 -> t0)", fontweight="bold")
ax2.set_xlabel("Passo Temporal")
ax2.set_ylabel("Aumento de Custo")
ax2.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig(RESULTADOS / "xai_explicabilidade_scania.png", dpi=300)

# =====================================================================
# 5. AUDITORIA DE VIES POR ESPECIFICACOES DO VEICULO (Spec_0 .. Spec_7)
# =====================================================================
print("\n[4/5] Executando Auditoria de Vies por Especificacao de Caminhao...")
val_specs = pd.read_csv(DATA / "validation_specifications.csv").set_index("vehicle_id").loc[val_ids]
df_eval = val_specs.copy()
df_eval["y_real"] = y_val
df_eval["y_pred"] = melhor_res["y_pred"]
df_eval["custo_individual"] = [CUSTO[r, p] for r, p in zip(y_val, melhor_res["y_pred"])]

registros_vies = []
for spec_col in val_specs.columns:
    for cat, grupo in df_eval.groupby(spec_col):
        if len(grupo) < 20:
            continue
        n_falhas = int((grupo["y_real"] > 0).sum())
        rec_risco = float((grupo.loc[grupo["y_real"] > 0, "y_pred"] > 0).mean()) if n_falhas > 0 else np.nan
        fpr_sub = float((grupo.loc[grupo["y_real"] == 0, "y_pred"] > 0).mean())
        custo_medio = float(grupo["custo_individual"].mean())
        registros_vies.append({
            "especificacao": spec_col,
            "categoria": str(cat),
            "qtd_veiculos": len(grupo),
            "falhas_reais": n_falhas,
            "custo_medio_veiculo": round(custo_medio, 2),
            "recall_risco": round(rec_risco, 4) if not np.isnan(rec_risco) else None,
            "taxa_falso_alarme": round(fpr_sub, 4)
        })

df_vies = pd.DataFrame(registros_vies)
df_vies.to_csv(RESULTADOS / "auditoria_vies_specs.csv", index=False)
print("\nResumo de Auditoria de Vies (Top 10 subgrupos com maior custo medio por veiculo):")
print(df_vies.sort_values("custo_medio_veiculo", ascending=False).head(10).to_string(index=False))

print(f"\n[5/5] PIPELINE CONCLUIDO EM {time.time() - t0:.1f}s!")
print(f"Artefatos salvos em: {RESULTADOS}")
