# Predição de Falhas em Componentes Automotivos (Scania Component X)

Projeto de **Manutenção Preditiva** baseado em **Deep Learning** aplicado a séries temporais multivariadas de sensores reais de frotas de caminhões Scania (*IDA 2024 Industrial Challenge*). O objetivo é prever a proximidade de falhas em um componente crítico (`Component X`) e minimizar o custo operacional da frota por meio de decisões bayesianas orientadas a risco financeiro.

---

## Visão Geral do Problema

Os dados operacionais são compostos por leituras acumuladas de **105 sensores** coletadas ao longo da vida útil de **23.550 veículos** no treinamento, **5.046 veículos** na validação e **5.045 veículos** no teste. O problema é modelado como uma classificação multiclasse em **5 níveis de criticidade** com base no Tempo Restante até a Falha (*RUL — Remaining Useful Life*):

* **Classe `0`:** Operação normal / sem falha próxima (`RUL > 48` ciclos)
* **Classe `1`:** Alerta preventivo inicial (`24 < RUL <= 48` ciclos)
* **Classe `2`:** Alerta moderado (`12 < RUL <= 24` ciclos)
* **Classe `3`:** Alerta avançado (`6 < RUL <= 12` ciclos)
* **Classe `4`:** Falha crítica iminente (`RUL <= 6` ciclos)

Devido à natureza assimétrica dos custos de manutenção — onde deixar um veículo falhar na rodovia custa até **500 unidades**, enquanto uma inspeção preventiva custa entre **7 e 10 unidades** —, o projeto utiliza a **Matriz de Custos Oficial Scania** como métrica principal de avaliação.

---

## Estrutura do Repositório

```text
scania-predictive-maintenance-dl/
│
├── data/                              # Dataset oficial (versionado via Git LFS)
│   ├── train_operational_readouts.csv
│   ├── train_specifications.csv
│   ├── train_tte.csv
│   ├── validation_operational_readouts.csv
│   ├── validation_specifications.csv
│   ├── validation_labels.csv
│   ├── test_operational_readouts.csv
│   ├── test_specifications.csv
│   ├── test_labels.csv
│   └── scania_processado.npz           # Gerado por preparar_labels.py; ignorado no Git
│
├── notebooks/
│   └── 01_eda.ipynb                   # Análise exploratória interativa
│
├── src/                               # Scripts de verificação, EDA, treino e avaliação
│   ├── verificar_dataset.py
│   ├── analise_exploratoria.py
│   ├── baseline.py
│   ├── preparar_labels.py
│   ├── treinar_scania.py
│   ├── otimizar_custo.py
│   ├── modelo_final_scania.py
│   ├── pipeline_avancado_scania.py
│   └── consolidar_resultados.py
│
├── models/                            # Modelos treinados e parâmetros de normalização
│   ├── modelo_scania_cnn_gru.keras
│   ├── modelo_final_scania.keras
│   ├── melhor_modelo_scania.keras
│   ├── scaler_params.npz
│   └── scaler_params_final.npz
│
├── documentation/                     # Ficha técnica e documentação oficial do desafio
│   ├── ficha_dataset.md
│   ├── eda.py
│   ├── 2024_IDA_challenge_v2.pdf
│   └── Scania_Component_X.pdf
│
├── resultados/                        # Gráficos, métricas e saídas de XAI/viés
│   ├── comparativo_modelos.csv
│   ├── eda/
│   ├── baseline/
│   └── otimizacao_dl/
│
├── .gitattributes                     # Rastreamento dos CSVs no Git LFS
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Metodologia e Arquiteturas

1. **Verificação e EDA:** Checagem de integridade e ausência de *data leakage* entre conjuntos (`src/verificar_dataset.py`, `src/analise_exploratoria.py` e `notebooks/01_eda.ipynb`).
2. **Pré-processamento:** `src/preparar_labels.py` extrai as últimas **15 leituras por veículo**, aplica *Forward Fill* dentro do veículo e preenche valores iniciais ausentes com zero. Gera tensores `float32` com 105 sensores e rótulos derivados de `train_tte.csv`/`validation_labels.csv`.
3. **Engenharia de Atributos:** As variantes temporais acrescentam deltas entre passos consecutivos; a normalização é ajustada no treinamento e reutilizada na validação.
4. **Arquiteturas Neurais:**
   * `1D-CNN + GRU` (`src/treinar_scania.py`, `src/modelo_final_scania.py`)
   * `1D-CNN + BiGRU` e `ResNet1D + Self-Attention` com calibração de temperatura e ajuste de *prior* (`src/pipeline_avancado_scania.py`)
5. **Decisão Bayesiana Sensível a Custo:** Seleção da classe que minimiza o custo esperado ($E[\text{Custo}] = P(y|x) \cdot C$).

---

## Resultados Experimentais (Validação)

Resultados atualizados em 09/12/2026:

| Abordagem / Modelo | Custo Scania | F1 Macro | Recall risco (>0) | Recall classe 4 | Falsos alarmes |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Sempre classe 0 | 57.400 | 0,1973 | 0,00% | 0,00% | 0,00% |
| Regressão logística | 49.637 | 0,1746 | 42,65% | 30,26% | 31,04% |
| CNN-GRU (argmax) | 54.954 | 0,2094 | 5,15% | 7,89% | 1,96% |
| CNN-GRU (decisão sensível a custo) | 49.556 | 0,0060 | 100,00% | 100,00% | 99,98% |
| CNN-GRU + deltas (decisão sensível a custo) | 42.358 | 0,1364 | 70,59% | 73,68% | 52,44% |
| **CNN-BiGRU (calibrado + custo)** | **36.666** | **0,1604** | 68,38% | 72,37% | 39,98% |
| ResNet1D + Self-Attention (calibrado + custo) | 37.807 | 0,1342 | 80,15% | 82,89% | 55,23% |

O classificador de menor custo foi a CNN-BiGRU calibrada. O custo é a métrica operacional principal, mas deve ser interpretado junto ao recall e à taxa de falsos alarmes: a regra de custo da CNN-GRU, por exemplo, classifica quase todos os veículos como críticos. O baseline ingênuo de classe 0 mantém acurácia de 97,30% devido ao desbalanceamento, mas não detecta falhas.

Todos os valores são resultados de desenvolvimento na validação. O pipeline avançado estima calibração usando rótulos da própria validação; portanto, essas métricas não constituem uma avaliação independente. Os CSVs de teste foram apenas verificados quanto à existência, sem leitura de conteúdo.

O comparativo completo está em `resultados/comparativo_modelos.csv`. Gráficos de EDA e curvas de aprendizado, matriz de custo, importância de sensores/tempo e auditoria por especificação estão em `resultados/`.

---

## Como Executar

### 1. Clonar o repositório com Git LFS

Os arquivos `.csv` em `data/` (cerca de 1,65 GB no total) são armazenados via **Git LFS**. Instale o Git LFS antes de clonar:

```bash
git lfs install
git clone https://github.com/Willian1Souza/scania-predictive-maintenance-dl.git
cd scania-predictive-maintenance-dl
git lfs pull
```

### 2. Instalar dependências

Recomenda-se Python **3.10+**:

```bash
pip install -r requirements.txt
```

### 3. Executar o pipeline

```bash
# Verificar integridade do dataset e gerar análise exploratória
python src/verificar_dataset.py
python src/analise_exploratoria.py

# Pipeline de Deep Learning (1D-CNN + GRU)
python src/preparar_labels.py

# Baseline clássico (usa o scania_processado.npz gerado acima)
python src/baseline.py

python src/treinar_scania.py
python src/otimizar_custo.py
python src/modelo_final_scania.py

# Pipeline avançado (1D-CNN+BiGRU vs ResNet1D+Attention, XAI e auditoria de viés)
python src/pipeline_avancado_scania.py

# Consolidar métricas dos baselines e modelos treinados
python src/consolidar_resultados.py
```

---

## Referência do Dataset

* SCANIA CV AB; STOCKHOLM UNIVERSITY. *SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance*. Versão 3, 2025. DOI: `10.5878/bnh5-ka77`.
