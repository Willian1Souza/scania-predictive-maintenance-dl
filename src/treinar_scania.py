import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# 1. Carregar os tensores 3D processados
RAIZ = Path(__file__).resolve().parents[1]
pasta_modelos = RAIZ / "models"
pasta_modelos.mkdir(parents=True, exist_ok=True)
dados = np.load(RAIZ / "data" / "scania_processado.npz")

X_train = dados["X_train"]
y_train = dados["y_train"]
X_val = dados["X_val"]
y_val = dados["y_val"]

print(f"Dados carregados -> X_train: {X_train.shape} | X_val: {X_val.shape}")
print(
    "Classes Treino:",
    dict(zip(*np.unique(y_train, return_counts=True))),
)
print(
    "Classes Validação:",
    dict(zip(*np.unique(y_val, return_counts=True))),
)

# 2. Normalização 3D (achata para 2D, aplica StandardScaler no treino, e volta para 3D)
n_train, seq_len, n_features = X_train.shape
n_val = X_val.shape[0]

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(
    X_train.reshape(-1, n_features)
).reshape(n_train, seq_len, n_features)
X_val_norm = scaler.transform(
    X_val.reshape(-1, n_features)
).reshape(n_val, seq_len, n_features)

# 3. Calcular pesos suavizados das classes (raiz quadrada evita explosão de falsos positivos)
classes = np.unique(y_train)
pesos_brutos = compute_class_weight(
    class_weight="balanced", classes=classes, y=y_train
)
pesos_suavizados = np.sqrt(pesos_brutos)
class_weights = dict(zip(classes, pesos_suavizados))
print("\nPesos suavizados aplicados às classes:", {k: round(v, 2) for k, v in class_weights.items()})

# 4. Arquitetura Híbrida: 1D-CNN + GRU (Convolucional Temporal + Recorrente)
tf.random.set_seed(42)

model = models.Sequential([
    layers.Input(shape=(seq_len, n_features)),
    
    # Camada Convolucional 1D extrai padrões locais entre sensores consecutivos
    layers.Conv1D(filters=64, kernel_size=3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    # Camada GRU captura a evolução da degradação ao longo dos 15 time_steps
    layers.GRU(64, return_sequences=False),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    # Camadas densas de decisão
    layers.Dense(32, activation="relu"),
    layers.Dense(5, activation="softmax")  # 5 classes (0 a 4)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks para parar no melhor ponto e reduzir learning rate se estagnar
early_stop = callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5
)

# 5. Treinamento
print("\n--- Iniciando Treinamento ---")
history = model.fit(
    X_train_norm,
    y_train,
    validation_data=(X_val_norm, y_val),
    epochs=40,
    batch_size=64,
    class_weight=class_weights,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# 6. Avaliação na Base de Validação Real
y_pred_probs = model.predict(X_val_norm)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\n--- Relatório de Classificação (Validação Scania) ---")
print(classification_report(y_val, y_pred, digits=4, zero_division=0))

print("Matriz de Confusão (Validação):")
cm = confusion_matrix(y_val, y_pred)
print(cm)

# 7. Cálculo do Custo Total Oficial do Desafio Scania (IDA 2024)
# Matriz de custos oficial (linhas = real, colunas = predito):
# Perder uma falha iminente (classe 4 prevista como 0) custa 500! Falso alarme custa 7 a 10.
cost_matrix = np.array([
    [0,   7,   8,   9,  10],
    [200, 0,   7,   8,   9],
    [300, 200, 0,   7,   8],
    [400, 300, 200, 0,   7],
    [500, 400, 300, 200, 0]
])
custo_total = np.sum(cm * cost_matrix)
print(f"\nCusto Total de Manutenção na Validação (Métrica Oficial Scania): {custo_total}")

# Salvar o modelo treinado
model.save(pasta_modelos / "modelo_scania_cnn_gru.keras")