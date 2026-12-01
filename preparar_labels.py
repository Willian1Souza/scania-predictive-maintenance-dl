from pathlib import Path
import time
import numpy as np
import pandas as pd

t0 = time.time()
pasta_data = Path(__file__).resolve().parent / "data"

# 1. Conferir distribuição das classes na validação
val_labels = pd.read_csv(pasta_data / "validation_labels.csv")
print("Distribuição das classes na Validação (validation_labels.csv):")
print(val_labels["class_label"].value_counts().sort_index())

train_tte = pd.read_csv(pasta_data / "train_tte.csv").set_index("vehicle_id")


def extrair_vetorizado(caminho_csv, seq_len=15):
  t_inicio = time.time()
  print(f"\nLendo {caminho_csv.name} com engine='pyarrow'...")
  # Leitura multi-thread em C++ (muito mais rápida que Python puro)
  df = pd.read_csv(caminho_csv, engine="pyarrow")
  print(f"  Arquivo carregado ({df.shape[0]:,} linhas) em {time.time() - t_inicio:.1f}s.")

  sensor_cols = [c for c in df.columns if c not in ["vehicle_id", "time_step"]]
  df[sensor_cols] = df[sensor_cols].astype(np.float32)

  # Mantém apenas as últimas 'seq_len' linhas de cada veículo antes de preencher NaNs
  df_tail = df.groupby("vehicle_id", sort=False).tail(seq_len).copy()
  df_tail[sensor_cols] = (
      df_tail.groupby("vehicle_id", sort=False)[sensor_cols].ffill().fillna(0.0)
  )

  # Constrói o tensor 3D: (veiculos, seq_len, 105)
  grupos = df_tail.groupby("vehicle_id", sort=False)
  n_veiculos = len(grupos)
  n_features = len(sensor_cols)

  X_3d = np.zeros((n_veiculos, seq_len, n_features), dtype=np.float32)
  veiculos_ids = np.zeros(n_veiculos, dtype=np.int32)
  ultimos_timesteps = np.zeros(n_veiculos, dtype=np.float32)

  for idx, (vid, grupo) in enumerate(grupos):
    vals = grupo[sensor_cols].to_numpy(dtype=np.float32)
    X_3d[idx, -len(vals) :, :] = vals
    veiculos_ids[idx] = vid
    ultimos_timesteps[idx] = grupo["time_step"].iloc[-1]

  print(f"  Tensor 3D pronto em {time.time() - t_inicio:.1f}s!")
  return veiculos_ids, X_3d, ultimos_timesteps


SEQ_LEN = 15
train_ids, X_train_3d, train_last_ts = extrair_vetorizado(
    pasta_data / "train_operational_readouts.csv", seq_len=SEQ_LEN
)
val_ids, X_val_3d, _ = extrair_vetorizado(
    pasta_data / "validation_operational_readouts.csv", seq_len=SEQ_LEN
)

# Gerar rótulos de treino (0 a 4) com base no RUL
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
    else:
      y_train[idx] = 0

val_labels_indexed = val_labels.set_index("vehicle_id")
y_val = val_labels_indexed.loc[val_ids, "class_label"].to_numpy(dtype=np.int64)

arquivo_saida = Path(__file__).resolve().parent / "scania_processado.npz"
np.savez_compressed(
    arquivo_saida,
    X_train=X_train_3d,
    y_train=y_train,
    X_val=X_val_3d,
    y_val=y_val,
)

print("\n" + "=" * 60)
print(f"SUCESSO TOTAL em {time.time() - t0:.1f}s! Arquivo salvo: {arquivo_saida.name}")
print(f"X_train shape: {X_train_3d.shape} | y_train shape: {y_train.shape}")
print(f"X_val shape:   {X_val_3d.shape}   | y_val shape:   {y_val.shape}")
print(
    "Distribuição de classes no Treino:",
    dict(zip(*np.unique(y_train, return_counts=True))),
)