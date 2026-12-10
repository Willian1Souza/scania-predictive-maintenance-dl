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
│   └── test_labels.csv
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
│   └── pipeline_avancado_scania.py
│
├── models/                            # Modelos treinados e parâmetros de normalização
│   ├── modelo_scania_cnn_gru.keras
│   ├── modelo_final_scania.keras
│   └── scaler_params.npz
│
├── documentation/                     # Ficha técnica e documentação oficial do desafio
│   ├── ficha_dataset.md
│   ├── eda.py
│   ├── 2024_IDA_challenge_v2.pdf
│   └── Scania_Component_X.pdf
│
├── resultados/                        # Gráficos, métricas e saídas de XAI/viés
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
2. **Extração Temporal Otimizada:** Leitura vetorizada com `pyarrow`, aplicação de *Forward Fill* por veículo e extração de janelas temporais dos últimos **15 ciclos** em tensores 3D (`src/preparar_labels.py`).
3. **Engenharia de Atributos (Taxas de Variação):** Cálculo das derivadas discretas (`deltas`) entre ciclos consecutivos para capturar a velocidade de degradação dos sensores acumulados.
4. **Arquiteturas Neurais:**
   * `1D-CNN + GRU` (`src/treinar_scania.py`, `src/modelo_final_scania.py`)
   * `1D-CNN + BiGRU` e `ResNet1D + Self-Attention` com calibração de temperatura e ajuste de *prior* (`src/pipeline_avancado_scania.py`)
5. **Decisão Bayesiana Sensível a Custo:** Seleção da classe que minimiza o custo esperado ($E[\text{Custo}] = P(y|x) \cdot C$).

---

## Resultados Experimentais (Validação)

| Abordagem / Modelo | Custo Scania | Recall Classe 4 | Recall Risco (>0) | F1 Macro |
| :--- | :---: | :---: | :---: | :---: |
| **Sempre Classe 0** (Baseline ingênuo) | `57.400` | 0,00% | 0,00% | 0,1973 |
| **Regressão Logística** (Baseline clássico) | `44.319` | 65,79% | 61,76% | 0,1482 |
| **1D-CNN + BiGRU** (Calibrado T=0,96 + Custo) | `43.327` | 53,95% | 53,68% | 0,1685 |
| **ResNet1D + Self-Attention** (Calibrado T=1,00 + Custo) | **`35.561`** | **76,32%** | **73,53%** | 0,1566 |

Os resultados completos, gráficos de XAI (*Permutation Importance*) e auditoria de viés por especificações (`Spec_0` a `Spec_7`) estão disponíveis em `resultados/`.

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

# Baseline clássico
python src/baseline.py

# Pipeline de Deep Learning (1D-CNN + GRU)
python src/preparar_labels.py
python src/treinar_scania.py
python src/otimizar_custo.py
python src/modelo_final_scania.py

# Pipeline avançado (1D-CNN+BiGRU vs ResNet1D+Attention, XAI e auditoria de viés)
python src/pipeline_avancado_scania.py
```

---

## Referência do Dataset

* SCANIA CV AB; STOCKHOLM UNIVERSITY. *SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance*. Versão 3, 2025. DOI: `10.5878/bnh5-ka77`.
