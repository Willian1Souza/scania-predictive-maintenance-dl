# Manutenção Preditiva com Redes Neurais — Scania Component X

Projeto Integrador da UC13 — Desenvolver Redes Neurais Artificiais.

**Instituição:** SENAC Mato Grosso
**Instrutora:** Rafaela Francisco
**Grupo:** 5
**Integrantes:** Diego Gubert Canavarros, Willian, Vinicius e Luiz
**Área:** Indústria e manutenção automotiva
**Data:** Dezembro de 2026

---

## 1. Visão Geral

Este projeto aplica técnicas de Deep Learning à manutenção preditiva de componentes automotivos, utilizando séries temporais multivariadas de veículos Scania disponibilizadas no IDA 2024 Industrial Challenge.

O objetivo é antecipar situações de risco relacionadas ao Component X e apoiar decisões de manutenção, minimizando o custo esperado de intervenções inadequadas e falhas não detectadas.

A solução combina:

- Redes neurais para processamento de séries temporais.
- Engenharia de atributos temporais.
- Calibração de probabilidades.
- Decisão sensível a custos.
- Explicabilidade local.
- Análise de desempenho por subgrupos.
- Simulação de impacto de negócio.
- Demonstração interativa de inferência.

O sistema é um protótipo acadêmico de apoio à decisão, não um diagnóstico mecânico definitivo.

---

## 2. Problema e Inovação

Falhas inesperadas em componentes de caminhões podem provocar interrupções logísticas, indisponibilidade de veículos e custos adicionais de manutenção.

A proposta consiste em utilizar o histórico operacional dos veículos para estimar classes de urgência de manutenção.

O diferencial da solução está na integração entre redes neurais temporais e uma estratégia de decisão baseada no custo esperado, considerando que os custos de subestimar e superestimar uma situação de risco são diferentes.

As arquiteturas neurais foram escolhidas pela capacidade de identificar padrões temporais e relações não lineares entre atributos operacionais.

A utilização de um baseline clássico permite verificar se a maior complexidade das redes neurais produz benefícios na métrica operacional.

---

## 3. Dataset

**Dataset:** Scania Component X
**Origem:** Scania CV AB e Stockholm University
**Desafio:** IDA 2024 Industrial Challenge
**Versão:** 3
**DOI:** 10.5878/bnh5-ka77

https://doi.org/10.5878/bnh5-ka77

### Distribuição dos dados

| Conjunto    | Veículos |
| ----------- | --------: |
| Treinamento |    23.550 |
| Validação |     5.046 |
| Teste       |     5.045 |
| Total       |    33.641 |

Os dados incluem 105 atributos operacionais anonimizados, informações temporais e oito especificações categóricas dos veículos.

O projeto utiliza a divisão oficial do dataset, com verificação de sobreposição de identificadores entre os conjuntos.

A documentação e as informações sobre origem e condições de uso do dataset estão disponíveis em `documentation/` e na página oficial associada ao DOI.

### Classes de criticidade

| Classe | Intervalo de RUL | Interpretação                     |
| ------ | ---------------- | ----------------------------------- |
| 0      | RUL > 48         | Operação normal / menor urgência |
| 1      | 24 < RUL <= 48   | Alerta preventivo inicial           |
| 2      | 12 < RUL <= 24   | Alerta moderado                     |
| 3      | 6 < RUL <= 12    | Alerta avançado                    |
| 4      | RUL <= 6         | Maior urgência                     |

RUL significa Remaining Useful Life, ou vida útil restante.

Os intervalos seguem a representação temporal do dataset, sem conversão direta para horas ou dias.

O problema apresenta forte desbalanceamento. Na validação, aproximadamente 97,30% dos veículos pertencem à classe 0.

---

## 4. Análise Exploratória e Pré-processamento

O processamento inclui:

- Verificação da integridade dos dados.
- Análise da distribuição das classes.
- Identificação de valores ausentes.
- Verificação de duplicidades.
- Verificação de sobreposição entre conj
- Extração das últimas 15 leituras por veículo.
- Preenchimento de valores ausentes.
- Preenchimento inicial com zeros.
- Engenharia de atributos por diferenças temporais.
- Normalização ajustada exclusivamente com os dados de treinamento.

A arquitetura final utiliza janelas de 15 passos temporais e 212 atributos por passo, incluindo os atributos originais, a variável temporal e suas diferenças consecutivas.

A ficha técnica e as evidências da análise exploratória estão disponíveis em:

- `documentation/ficha_dataset.md`
- `notebooks/01_eda.ipynb`
- `resultados/eda/`

---

## 5. Modelagem

Foram estudadas e comparadas as seguintes abordagens:

- Baseline constante.
- Regressão logística.
- CNN-GRU.
- CNN-GRU com atributos temporais adicionais.
- CNN-BiGRU.
- ResNet1D com Self-Attention.

O desenvolvimento inclui regularização, callbacks, experimentação de configurações arquiteturais e estratégias de decisão sensíveis ao desbalanceamento e aos custos.

### Modelo final

A arquitetura selecionada foi a CNN-BiGRU calibrada, por apresentar o menor custo na validação entre as abordagens comparadas.

| Característica       | Configuração       |
| --------------------- | -------------------- |
| Arquitetura           | CNN-BiGRU            |
| Janela temporal       | 15 leituras          |
| Atributos por leitura | 212                  |
| Classes de saída     | 5                    |
| Parâmetros totais    | 146.693              |
| Função de saída    | Softmax              |
| Regra de decisão     | Menor custo esperado |

O modelo treinado está disponível em:

`models/melhor_modelo_scania.keras`

Os parâmetros necessários para reproduzir a inferência estão disponíveis em:

`models/bundle_inferencia.npz`

---

## 6. Decisão Sensível a Custos

A classe selecionada não corresponde necessariamente à classe de maior probabilidade.

O sistema calcula o custo esperado de cada decisão utilizando as probabilidades calibradas e a matriz de custos do desafio.

$$
a^*(x)=\arg\min_a \sum_{i=0}^{4} P(y=i\mid x)C_{i,a}
$$

### Matriz de custos

As linhas representam as classes reais e as colunas representam as decisões previstas.

| Real / Prevista |   0 |   1 |   2 |   3 |  4 |
| --------------- | --: | --: | --: | --: | -: |
| 0               |   0 |   7 |   8 |   9 | 10 |
| 1               | 200 |   0 |   7 |   8 |  9 |
| 2               | 300 | 200 |   0 |   7 |  8 |
| 3               | 400 | 300 | 200 |   0 |  7 |
| 4               | 500 | 400 | 300 | 200 |  0 |

Os valores representam unidades de custo, não valores monetários em reais.

Essa estratégia penaliza mais intensamente decisões que subestimam a urgência de manutenção.

---

## 7. Resultados Experimentais — Validação

| Abordagem                     |     Custo Scania |         F1 Macro |  Recall de risco |  Recall classe 4 | Falsos positivos |
| ----------------------------- | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: |
| Sempre classe 0               |           57.400 |           0,1973 |            0,00% |            0,00% |            0,00% |
| Regressão logística         |           49.637 |           0,1746 |           42,65% |           30,26% |           31,04% |
| CNN-GRU (argmax)              |           54.954 |           0,2094 |            5,15% |            7,89% |            1,96% |
| CNN-GRU (custo)               |           49.556 |           0,0060 |          100,00% |          100,00% |           99,98% |
| CNN-GRU + deltas              |           42.358 |           0,1364 |           70,59% |           73,68% |           52,44% |
| **CNN-BiGRU calibrada** | **36.666** | **0,1604** | **68,38%** | **72,37%** | **39,98%** |
| ResNet1D + Self-Attention     |           37.807 |           0,1342 |           80,15% |           82,89% |           55,23% |

A CNN-BiGRU foi selecionada pelo menor custo observado na validação.

As métricas desta etapa são resultados de desenvolvimento. Parte dos dados de validação foi utilizada na calibração, portanto esses resultados não constituem uma avaliação independente.

O comparativo completo encontra-se em:

`resultados/comparativo_modelos.csv`

---

## 8. Avaliação Final — Teste Oficial

A avaliação final foi realizada em 10/12/2026, utilizando o modelo e os parâmetros de inferência previamente congelados.

O procedimento inclui verificação de integridade dos artefatos, registro de hashes e verificação de sobreposição entre os conjuntos.

### Resultados

| Métrica                 | Resultado |
| ------------------------ | --------: |
| Veículos avaliados      |     5.045 |
| Custo sem o modelo       |    56.100 |
| Custo com o modelo       |    41.557 |
| Economia simulada        |    14.543 |
| Redução de custo       |    25,92% |
| Acurácia                |    55,54% |
| F1 Macro                 |    0,1571 |
| Recall de risco          |    65,49% |
| Recall da classe 4       |    65,00% |
| Precisão de risco       |     4,16% |
| Taxa de falsos positivos |    43,67% |

### Matriz de confusão

![Matriz de confusão do teste oficial](resultados/avaliacao_final/matriz_confusao_teste.png)

Considerando a detecção binária de risco, com as classes 1 a 4 representando situações de alerta:

| Resultado             | Quantidade |
| --------------------- | ---------: |
| Verdadeiros negativos |      2.762 |
| Verdadeiros positivos |         93 |
| Falsos positivos      |      2.141 |
| Falsos negativos      |         49 |

Apesar da redução do custo simulado, o modelo apresenta uma taxa elevada de falsos alarmes e baixa precisão de risco.

Esses resultados limitam sua utilização direta em ambientes operacionais sem validações adicionais.

As evidências completas estão em:

`resultados/avaliacao_final/`

O teste oficial não deve ser repetido para selecionar modelos, ajustar hiperparâmetros ou recalibrar probabilidades.

---

## 9. Explicabilidade — XAI

A explicabilidade foi realizada por meio de perturbação local dos atributos operacionais e análise da influência dessas alterações sobre a margem da decisão sensível a custos.

Foram analisados três acertos e três erros do teste oficial.

| Veículo | Classe real | Classe prevista | Resultado               |
| -------- | ----------: | --------------: | ----------------------- |
| 7        |           0 |               0 | Acerto                  |
| 29318    |           3 |               3 | Acerto                  |
| 1673     |           4 |               4 | Acerto                  |
| 1        |           0 |               4 | Falso alarme            |
| 1502     |           4 |               0 | Risco não detectado    |
| 4448     |           2 |               4 | Urgência superestimada |

![Explicabilidade dos seis casos](resultados/explicabilidade/xai_seis_casos.png)

A variável `time_step` apareceu entre os cinco atributos mais influentes em cinco dos seis casos analisados.

Esse comportamento indica uma possível dependência da informação temporal, mas não comprova a existência de um atalho indevido.

Como os atributos são anonimizados, não é possível estabelecer interpretações mecânicas ou relações causais definitivas.

As perturbações também podem produzir combinações de atributos pouco representativas das condições operacionais reais.

O relatório completo está disponível em:

[resultados/explicabilidade/relatorio_xai.md](resultados/explicabilidade/relatorio_xai.md)

---

## 10. Análise de Viés

A análise de desempenho por subgrupos utilizou as oito especificações categóricas dos veículos, de `Spec_0` até `Spec_7`.

Foram calculados:

- Recall de risco.
- Taxa de falsos positivos.
- Precisão de risco.
- Acurácia multiclasse.
- Custo médio por veículo.
- Representatividade dos subgrupos.

Foram analisados 88 subgrupos, dos quais 13 apresentaram pelo menos 20 casos positivos.

O limite de 20 casos positivos foi adotado como critério exploratório, sem representar garantia de significância estatística.

### Diferenças de recall

| Especificação | Diferença entre categorias comparáveis |
| --------------- | ---------------------------------------: |
| Spec_5          |                  8,93 pontos percentuais |
| Spec_3          |                  6,99 pontos percentuais |
| Spec_7          |                  5,71 pontos percentuais |
| Spec_6          |                    0,47 ponto percentual |

A maior diferença entre as categorias comparáveis foi observada na especificação `Spec_5`.

| Métrica         |   Cat0 |   Cat1 |
| ---------------- | -----: | -----: |
| Veículos        |  4.034 |    590 |
| Recall de risco  | 65,45% | 56,52% |
| Falsos positivos | 43,50% | 46,21% |
| Custo médio     |   8,00 |  11,94 |

Possíveis causas incluem diferenças de representatividade e padrões operacionais entre configurações.

Como mitigação futura, propõe-se investigar a distribuição dos subgrupos no treinamento, avaliar técnicas de balanceamento e monitorar o desempenho em dados independentes.

As diferenças observadas são descritivas e não comprovam viés sistemático.

Relatório completo:

[resultados/analise_vies/relatorio_vies.md](resultados/analise_vies/relatorio_vies.md)

---

## 11. Impacto de Negócio

A simulação compara as decisões do modelo com uma referência que atribui a classe 0 a todos os veículos.

Essa referência não representa uma política real de manutenção observada.

### Impacto por tipo de decisão

| Tipo de decisão          |      Quantidade | Economia simulada |
| ------------------------- | --------------: | ----------------: |
| Verdadeiro negativo       |           2.762 |                 0 |
| Falso positivo            |           2.141 |           -21.145 |
| Falso negativo            |              49 |                 0 |
| Acerto de classe de risco |              40 |            19.900 |
| Urgência subestimada     |               1 |               200 |
| Urgência superestimada   |              52 |            15.588 |
| **Total**           | **5.045** |  **14.543** |

Os falsos negativos produziram um custo de 19.700 unidades. A economia é zero nessa categoria porque o cenário de referência também não detecta esses riscos.

### Ganho por acerto de classe

| Classe real | Unidades de custo evitadas |
| ----------- | -------------------------: |
| 0           |                          0 |
| 1           |                        200 |
| 2           |                        300 |
| 3           |                        400 |
| 4           |                        500 |

### Cenários simulados

| Cenário   |    Sem IA |    Com IA |  Economia | Redução |
| ---------- | --------: | --------: | --------: | --------: |
| Pessimista | 42.075,00 | 41.946,25 |    128,75 |     0,31% |
| Realista   | 56.100,00 | 41.557,00 | 14.543,00 |    25,92% |
| Otimista   | 70.125,00 | 41.167,75 | 28.957,25 |    41,29% |

### Premissas

- Pessimista: redução de 25% no custo de subestimar a urgência e aumento de 25% no custo de superestimá-la.
- Realista: utilização da matriz original do desafio.
- Otimista: aumento de 25% no custo de subestimar a urgência e redução de 25% no custo de superestimá-la.

As decisões originais do modelo foram mantidas em todos os cenários.

Os fatores de 25% são hipóteses de análise de sensibilidade, não estimativas financeiras verificadas.

Não foram considerados custos de implantação e operação do sistema.

Relatório completo:

[resultados/impacto_negocio/relatorio_impacto.md](resultados/impacto_negocio/relatorio_impacto.md)

---

## 12. Demonstração Interativa

A demonstração utiliza um notebook Jupyter funcional, executado localmente no VS Code.

[Notebook de demonstração](notebooks/02_demonstracao.ipynb)

O notebook permite:

1. Selecionar uma das três amostras operacionais.
2. Executar o pré-processamento.
3. Realizar a inferência com a CNN-BiGRU treinada.
4. Visualizar as probabilidades calibradas.
5. Identificar a classe de menor custo esperado.
6. Informar um CSV externo compatível.

As três amostras foram extraídas de janelas temporais diferentes das utilizadas na avaliação oficial.

Elas pertencem ao mesmo dataset e não constituem uma coleta externa independente.

A inferência é realizada durante a execução do notebook, sem resultados fixos previamente programados.

Não é necessário retreinar o modelo ou acessar serviços externos.

---

## 13. Estrutura do Repositório

```text
scania-predictive-maintenance-dl/
|
|-- data/
|   |-- Dados oficiais de treinamento, validacao e teste
|   |-- demo_amostra_1.csv
|   |-- demo_amostra_2.csv
|   |-- demo_amostra_3.csv
|
|-- notebooks/
|   |-- 01_eda.ipynb
|   |-- 02_demonstracao.ipynb
|
|-- src/
|   |-- verificar_dataset.py
|   |-- analise_exploratoria.py
|   |-- preparar_labels.py
|   |-- baseline.py
|   |-- treinar_scania.py
|   |-- otimizar_custo.py
|   |-- modelo_final_scania.py
|   |-- pipeline_avancado_scania.py
|   |-- consolidar_resultados.py
|   |-- inferencia_scania.py
|   |-- avaliacao_final_scania.py
|   |-- explicabilidade_scania.py
|   |-- analise_vies_scania.py
|   |-- impacto_negocio_scania.py
|
|-- models/
|   |-- modelo_scania_cnn_gru.keras
|   |-- modelo_final_scania.keras
|   |-- melhor_modelo_scania.keras
|   |-- bundle_inferencia.npz
|   |-- Parametros auxiliares de normalizacao
|
|-- documentation/
|   |-- ficha_dataset.md
|   |-- Documentacao oficial do desafio
|
|-- resultados/
|   |-- comparativo_modelos.csv
|   |-- eda/
|   |-- baseline/
|   |-- otimizacao_dl/
|   |-- inferencia/
|   |-- avaliacao_final/
|   |-- explicabilidade/
|   |-- analise_vies/
|   |-- impacto_negocio/
|
|-- .gitattributes
|-- .gitignore
|-- requirements.txt
|-- README.md
```

---

## 14. Instalação e Execução

### Pré-requisitos

- Python 3.11.
- Git.
- Git LFS.
- VS Code.
- Extensões Python e Jupyter do VS Code.

O ambiente de execução foi validado com Python 3.11 e TensorFlow 2.22.0.

### Clonar o repositório

```powershell
git lfs install
git clone --branch feat/entrega-final https://github.com/Willian1Souza/scania-predictive-maintenance-dl.git
cd scania-predictive-maintenance-dl
git lfs pull
```

Os arquivos grandes são armazenados via Git LFS.

### Criar o ambiente virtual

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Instalar dependências

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

### Verificar os arquivos

```powershell
git lfs ls-files
```

### Executar a demonstração

Abra o arquivo:

`notebooks/02_demonstracao.ipynb`

Selecione o kernel Python do ambiente `.venv`.

Execute todas as células inicialmente.

Na seção de previsão, altere a variável `ESCOLHA` para 1, 2 ou 3 e execute novamente a célula correspondente.

### Executar a demonstração pelo terminal

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_demonstracao.ipynb --ExecutePreprocessor.timeout=300
```

### Consultar ou reproduzir as análises complementares

```powershell
python src/analise_vies_scania.py
python src/impacto_negocio_scania.py
```

Esses scripts utilizam as previsões já registradas na avaliação final.

Os resultados da explicabilidade também estão preservados no repositório.

### Pipeline de desenvolvimento

Os scripts originais de treinamento e comparação de arquiteturas foram mantidos para documentação e reprodutibilidade:

1. `src/verificar_dataset.py`
2. `src/analise_exploratoria.py`
3. `src/preparar_labels.py`
4. `src/baseline.py`
5. `src/treinar_scania.py`
6. `src/otimizar_custo.py`
7. `src/modelo_final_scania.py`
8. `src/pipeline_avancado_scania.py`
9. `src/consolidar_resultados.py`

A reprodução dos treinamentos deve ser feita em uma cópia separada do projeto, preservando os modelos e resultados congelados da entrega final.

Para utilizar o modelo salvo, não é necessário executar novamente esse pipeline.

---

## 15. Limitações

- Forte desbalanceamento entre as classes.
- Elevada taxa de falsos positivos.
- Baixa precisão na identificação de situações de risco.
- Dificuldade de distinguir classes intermediárias.
- Atributos operacionais anonimizados.
- Possível dependência excessiva de informações temporais.
- Limitações na representatividade de determinados subgrupos.
- Calibração e seleção de modelos realizadas durante o desenvolvimento com dados de validação.
- Tratamento simplificado dos veículos sem evento de falha observado.
- Custos simulados sem equivalência monetária comprovada.
- Ausência de validação prospectiva em uma frota independente.

O modelo não deve ser utilizado como mecanismo autônomo de decisão em situações críticas de segurança.

---

## 16. Trabalhos Futuros

- Redução da taxa de falsos alarmes.
- Melhoria da distinção entre níveis intermediários de criticidade.
- Investigação de possíveis atalhos temporais.
- Avaliação de estratégias de balanceamento.
- Investigação de técnicas de análise de sobrevivência para dados censurados.git diff --check -- README.md
- Validação em dados operacionais independentes.
- Avaliação de custos reais de implantação e manutenção.
- Monitoramento de desempenho em ambientes produtivos.

---

## 17. Conclusão

A arquitetura CNN-BiGRU calibrada, associada a uma estratégia de decisão sensível a custos, apresentou uma redução simulada de 25,92% no custo do teste oficial em comparação com a referência constante da classe 0.

O desenvolvimento demonstrou a aplicação de redes neurais artificiais a um problema industrial real, integrando avaliação experimental, explicabilidade, análise de viés, impacto de negócio e demonstração funcional.

Apesar das limitações identificadas, os resultados apresentam potencial para investigação futura de sistemas de apoio à manutenção preditiva.

---

## 18. Referências

SCANIA CV AB; STOCKHOLM UNIVERSITY. Scania Component X Dataset. Versão 3, 2025.

DOI: https://doi.org/10.5878/bnh5-ka77

IDA 2024 Industrial Challenge. Documentação técnica disponibilizada em `documentation/`.

TensorFlow: https://www.tensorflow.org/

Keras: https://keras.io/

Scikit-learn: https://scikit-learn.org/

SENAC. Projeto Integrador UC13 — Redes Neurais Artificiais aplicadas a problemas reais. Novembro de 2026.

---

Projeto acadêmico desenvolvido pelo Grupo 5 para a Unidade Curricular de Redes Neurais Artificiais do SENAC Mato Grosso.
