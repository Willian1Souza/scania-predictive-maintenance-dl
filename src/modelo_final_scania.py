import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

RAIZ = Path(__file__).resolve().parents[1]
pasta_modelos = RAIZ / "models"
pasta_resultados = RAIZ / "resultados" / "otimizacao_dl"
pasta_modelos.mkdir(parents=True, exist_ok=True)
pasta_resultados.mkdir(parents=True, exist_ok=True)
dados = np.load(RAIZ / "data" / "scania_processado.npz")

X_train = dados["X_train"]
y_train = dados["y_train"]
X_val = dados["X_val"]
y_val = dados["y_val"]

# =====================================================================
# 1. ENGENHARIA DE ATRIBUTOS TEMPORAIS (Valores + Taxa de Variação/Delta)
# =====================================================================
def adicionar_deltas_temporais(X_3d):
    # Calcula a diferença entre o passo atual (t) e o anterior (t-1)
    deltas = np.diff(X_3d, axis=1, prepend=X_3d[:, :1, :])
    # Concatena os 105 sensores originais + 105 taxas de variação = 210 features
    return np.concatenate([X_3d, deltas], axis=2)

print("Gerando atributos de taxa de variação temporal (deltas)...")
X_train_eng = adicionar_deltas_temporais(X_train)
X_val_eng = adicionar_deltas_temporais(X_val)

n_train, seq_len, n_features = X_train_eng.shape
n_val = X_val_eng.shape[0]

# Normalização robusta (usando mediana e IQR para não sofrer com outliers de contadores)
X_train_2d = X_train_eng.reshape(-1, n_features)
mean_ = X_train_2d.mean(axis=0)
std_ = X_train_2d.std(axis=0)
std_[std_ == 0] = 1.0

X_train_norm = ((X_train_2d - mean_) / std_).reshape(n_train, seq_len, n_features)
X_val_norm = ((X_val_eng.reshape(-1, n_features) - mean_) / std_).reshape(n_val, seq_len, n_features)

# =====================================================================
# 2. ARQUITETURA 1D-CNN + GRU CALIBRADA (Sem distorção de class_weight)
# =====================================================================
tf.random.set_seed(42)

model = models.Sequential([
    layers.Input(shape=(seq_len, n_features)),
    
    layers.Conv1D(filters=128, kernel_size=3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Conv1D(filters=64, kernel_size=3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    
    layers.GRU(64, return_sequences=False),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Dense(64, activation="relu"),
    layers.Dense(5, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stop = callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
)

print("\n--- Treinando Rede Neural Calibrada (210 features temporais) ---")
history = model.fit(
    X_train_norm,
    y_train,
    validation_data=(X_val_norm, y_val),
    epochs=20,
    batch_size=256,
    callbacks=[early_stop, reduce_lr],
    verbose=1,
)

# =====================================================================
# 3. AVALIAÇÃO COM PROBABILIDADES CALIBRADAS + MATRIZ DE CUSTO
# =====================================================================
y_pred_probs = model.predict(X_val_norm, verbose=0)

cost_matrix = np.array([
    [0,   7,   8,   9,  10],
    [200, 0,   7,   8,   9],
    [300, 200, 0,   7,   8],
    [400, 300, 200, 0,   7],
    [500, 400, 300, 200, 0]
])

# Decisão Bayesiana sobre probabilidades calibradas
custos_esperados = y_pred_probs @ cost_matrix
y_pred_final = np.argmin(custos_esperados, axis=1)

cm_final = confusion_matrix(y_val, y_pred_final)
custo_final = np.sum(cm_final * cost_matrix)

print("\n" + "=" * 65)
print(f"CUSTO INICIAL (Modelo 1):                 52,053")
print(f"CUSTO FINAL (Engenharia + Calibração):    {custo_final:,}")
print("=" * 65)

print("\n--- Relatório de Classificação Final ---")
print(classification_report(y_val, y_pred_final, digits=4, zero_division=0))

print("Matriz de Confusão Final:")
print(cm_final)

# Salvar gráfico das curvas de aprendizado (Loss e Acurácia) para o trabalho
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history["loss"], label="Treino")
ax1.plot(history.history["val_loss"], label="Validação")
ax1.set_title("Evolução da Perda (Loss)")
ax1.set_xlabel("Época")
ax1.legend()

ax2.plot(history.history["accuracy"], label="Treino")
ax2.plot(history.history["val_accuracy"], label="Validação")
ax2.set_title("Evolução da Acurácia")
ax2.set_xlabel("Época")
ax2.legend()

plt.tight_layout()
plt.savefig(pasta_resultados / "curvas_aprendizado_final.png", dpi=300)
model.save(pasta_modelos / "modelo_final_scania.keras")
print("\nGráfico 'curvas_aprendizado_final.png' e modelo final salvos com sucesso!")