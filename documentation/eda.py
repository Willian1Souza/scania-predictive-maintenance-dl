from pathlib import Path
import pandas as pd

# Sobe 1 nível a partir de 'documentation' para chegar na pasta raiz do dataset e entra em 'data'
pasta_base = Path(__file__).resolve().parents[1] / "data"

arquivos = [
    "train_operational_readouts.csv",
    "train_specifications.csv",
    "train_tte.csv",
    "validation_labels.csv",
]

for nome in arquivos:
  caminho = pasta_base / nome
  print("=" * 60)
  print(f"ARQUIVO: {nome}")
  df_sample = pd.read_csv(caminho, nrows=5)
  print(f"Total de colunas: {df_sample.shape[1]}")
  print("Colunas:", list(df_sample.columns))
  print("\nAmostra:")
  print(df_sample.head(3))

print("=" * 60)
tte = pd.read_csv(pasta_base / "train_tte.csv")
print(f"Total de veículos no treino: {len(tte)}")
print("Distribuição de falhas (in_study_repair):")
print(tte["in_study_repair"].value_counts())