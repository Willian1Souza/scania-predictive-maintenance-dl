import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

t0 = time.time()
RAIZ = Path(__file__).resolve().parents[1]
pasta_modelos = RAIZ / "models"
pasta_resultados = RAIZ / "resultados" / "otimizacao_dl"
pasta_modelos.mkdir(parents=True, exist_ok=True)
pasta_resultados.mkdir(parents=True, exist_ok=True)
arquivo_scaler = pasta_modelos / "scaler_params.npz"
dados = np.load(RAIZ / "data" / "scania_processado.npz")

X_val = dados["X_val"]
y_val = dados["y_val"]
n_val, seq_len, n_features = X_val.shape

# 1. Carrega ou extrai os parâmetros do Scaler (média e desvio padrão)
if arquivo_scaler.exists():
    sc = np.load(arquivo_scaler)
    mean_, scale_ = sc["mean_"], sc["scale_"]
else:
    print("Extraindo parâmetros de normalização do X_train (aguarde ~5s)...")
    X_train_2d = dados["X_train"].reshape(-1, n_features)
    mean_ = X_train_2d.mean(axis=0)
    scale_ = X_train_2d.std(axis=0)
    scale_[scale_ == 0] = 1.0
    np.savez(arquivo_scaler, mean_=mean_, scale_=scale_)
    print(f"Parâmetros salvos em {arquivo_scaler.name} ({time.time() - t0:.1f}s)")

# Normaliza apenas o X_val usando a média e desvio padrão do treino
X_val_norm = ((X_val.reshape(-1, n_features) - mean_) / scale_).reshape(n_val, seq_len, n_features)

# 2. Carregar modelo treinado e prever probabilidades
model = tf.keras.models.load_model(pasta_modelos / "modelo_scania_cnn_gru.keras")
y_pred_probs = model.predict(X_val_norm, verbose=0)

# Matriz de Custos Oficial Scania (linhas = real, colunas = predito)
cost_matrix = np.array([
    [0,   7,   8,   9,  10],
    [200, 0,   7,   8,   9],
    [300, 200, 0,   7,   8],
    [400, 300, 200, 0,   7],
    [500, 400, 300, 200, 0]
])

# Abordagem 1: Decisão Padrão (argmax)
y_pred_padrao = np.argmax(y_pred_probs, axis=1)
cm_padrao = confusion_matrix(y_val, y_pred_padrao)
custo_padrao = np.sum(cm_padrao * cost_matrix)

# Abordagem 2: Minimização do Custo Esperado (Bayes Optimal Decision)
custos_esperados = y_pred_probs @ cost_matrix
y_pred_otimizado = np.argmin(custos_esperados, axis=1)
cm_otimizado = confusion_matrix(y_val, y_pred_otimizado)
custo_otimizado = np.sum(cm_otimizado * cost_matrix)

print("\n" + "=" * 65)
print(f"CUSTO TOTAL PADRÃO (argmax):             {custo_padrao:,}")
print(f"CUSTO TOTAL OTIMIZADO (Sensível a Custo): {custo_otimizado:,}")
reducao_pct = ((custo_padrao - custo_otimizado) / custo_padrao) * 100
print(f"REDUÇÃO DE PREJUÍZO FINANCEIRO:          {reducao_pct:.2f}%")
print("=" * 65)

print("\n--- Relatório de Classificação OTIMIZADO ---")
print(classification_report(y_val, y_pred_otimizado, digits=4, zero_division=0))

print("Matriz de Confusão OTIMIZADA:")
print(cm_otimizado)

# 3. Gerar gráfico comparativo
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, cm, titulo in zip(
    axes,
    [cm_padrao, cm_otimizado],
    [f"Decisão Padrão (argmax)\nCusto Total: {custo_padrao:,}",
     f"Decisão Sensível a Custo\nCusto Total: {custo_otimizado:,} (-{reducao_pct:.1f}%)"]
):
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(titulo, fontsize=11, fontweight="bold")
    ax.set_xlabel("Classe Predita pelo Modelo")
    ax.set_ylabel("Classe Real do Caminhão")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    
    for i in range(5):
        for j in range(5):
            cor = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=cor, fontsize=9)

plt.tight_layout()
caminho_grafico = pasta_resultados / "comparacao_matriz_custo.png"
plt.savefig(caminho_grafico, dpi=300)
print(f"\nGráfico salvo em: {caminho_grafico.name} (Tempo total: {time.time() - t0:.1f}s)")