
# Ficha Técnica do Dataset — Scania Component X

## 1. Identificação

| Informação | Descrição |
|---|---|
| Nome | SCANIA Component X Dataset |
| Instituições | Scania CV AB e Universidade de Estocolmo |
| Versão utilizada | 3 |
| Publicação da versão | 09/04/2025 |
| Licença | Creative Commons Attribution 4.0 International |
| DOI | 10.5878/bnh5-ka77 |
| Tipo de dado | Séries temporais multivariadas |
| Aplicação | Manutenção preditiva |
| Formato | CSV |
| Dados pessoais | Não, conforme a fonte oficial |
| Tamanho disponibilizado | 1,54 GiB |

## 2. Contextualização

O dataset contém dados operacionais reais de uma frota de caminhões Scania, relacionados a um componente de motor anonimizado, denominado Component X.

A base permite desenvolver modelos de inteligência artificial destinados à identificação antecipada de riscos de falha, auxiliando o planejamento de intervenções preventivas e a redução de custos operacionais.

O projeto utiliza redes neurais artificiais para identificar padrões temporais associados à degradação do componente.

## 3. Dimensões do dataset

| Conjunto | Veículos | Leituras operacionais |
|---|---:|---:|
| Treinamento | 23.550 | 1.122.452 |
| Validação | 5.046 | 196.227 |
| Teste | 5.045 | 198.140 |
| Total | 33.641 | 1.516.819 |

Os valores de treinamento e validação foram confirmados pelos scripts de verificação desenvolvidos pelo grupo.

As dimensões do conjunto de teste foram obtidas na documentação científica oficial, sem acessar seu conteúdo durante a análise exploratória.

## 4. Organização dos arquivos

### Treinamento

- `train_operational_readouts.csv`: leituras operacionais dos veículos.
- `train_specifications.csv`: especificações técnicas anonimizadas.
- `train_tte.csv`: informações temporais e ocorrência de reparos.

### Validação

- `validation_operational_readouts.csv`: leituras operacionais.
- `validation_specifications.csv`: especificações técnicas.
- `validation_labels.csv`: classes reais associadas às últimas leituras.

### Teste

- `test_operational_readouts.csv`: leituras operacionais reservadas.
- `test_specifications.csv`: especificações técnicas.
- `test_labels.csv`: classes reais reservadas para a avaliação final.

## 5. Características dos dados

O dataset possui 105 atributos operacionais derivados de 14 variáveis anonimizadas, organizadas em:

- 8 contadores numéricos.
- 6 histogramas.
- 8 especificações técnicas categóricas adicionais.
- Identificador de veículo.
- Identificador temporal.

### Variáveis principais

| Variável | Finalidade |
|---|---|
| vehicle_id | Identificação anonimizada do veículo |
| time_step | Informação temporal da leitura |
| in_study_repair | Indicação de reparo durante o estudo |
| length_of_study_time_step | Duração do período observado |
| class_label | Classe associada ao horizonte temporal da falha |
| Spec_0 a Spec_7 | Especificações técnicas anonimizadas |

## 6. Variável-alvo

O problema é tratado como uma classificação multiclasse com cinco categorias, relacionadas à proximidade temporal de uma falha.

| Classe | Horizonte temporal de referência |
|---|---|
| 0 | Mais de 48 passos temporais |
| 1 | Entre 24 e 48 passos temporais |
| 2 | Entre 12 e 24 passos temporais |
| 3 | Entre 6 e 12 passos temporais |
| 4 | Entre 0 e 6 passos temporais |

Os limites exatos de cada intervalo devem seguir a documentação oficial durante a geração dos rótulos.

Os passos temporais não devem ser interpretados diretamente como horas ou dias, pois a escala temporal foi anonimizada.

## 7. Análise exploratória dos dados

### 7.1 Distribuição das classes

A análise do conjunto de validação apresentou os seguintes resultados:

| Classe | Quantidade | Percentual |
|---|---:|---:|
| 0 | 4.910 | 97,30% |
| 1 | 16 | 0,32% |
| 2 | 14 | 0,28% |
| 3 | 30 | 0,59% |
| 4 | 76 | 1,51% |
| Total | 5.046 | 100% |

![Distribuição das classes](../resultados/eda/01_distribuicao_classes.png)

Existe um desbalanceamento significativo entre as classes. Um classificador que previsse exclusivamente a classe 0 alcançaria aproximadamente 97,30% de acurácia na validação, mesmo sem identificar as classes minoritárias.

Portanto, a acurácia não deverá ser utilizada isoladamente para avaliar o desempenho do modelo.

### 7.2 Ocorrência de reparos

| Situação | Quantidade | Percentual |
|---|---:|---:|
| Sem reparo observado | 21.278 | 90,35% |
| Com reparo observado | 2.272 | 9,65% |
| Total | 23.550 | 100% |

![Ocorrência de reparos](../resultados/eda/02_distribuicao_reparos.png)

A ausência de reparo durante o estudo não comprova que o componente permanecerá indefinidamente livre de falhas.

Essa característica deverá ser considerada durante a construção dos rótulos de treinamento.

### 7.3 Valores ausentes

Os valores ausentes são concentrados em alguns sensores; a média calculada sobre os atributos operacionais foi de aproximadamente 30% nos dois conjuntos.

| Grupo de atributos | Treinamento | Validação |
|---|---:|---:|
| Média dos atributos operacionais | 30,09% | 29,29% |
| Sensores `291_0` a `291_10` | 85,78% | 80,77% |
| Sensores `459_*` com maior ausência | 74,42% | 71,19% |

![Valores ausentes](../resultados/eda/03_valores_ausentes.png)

A preparação preenche lacunas temporais por veículo com *Forward Fill* e valores iniciais remanescentes com zero. A alta proporção em sensores específicos deve ser considerada ao interpretar seus sinais e a importância calculada pelos modelos.

### 7.4 Evolução temporal

![Evolução dos contadores](../resultados/eda/04_evolucao_contadores.png)

A análise exploratória do veículo 0 identificou contadores com crescimento acumulativo, períodos de estabilidade e diferentes escalas numéricas.

Essas características justificam a investigação de técnicas de normalização, engenharia de atributos temporais e arquiteturas neurais capazes de processar sequências.

O veículo analisado representa um exemplo exploratório e não deve ser considerado representativo de toda a frota.

### 7.5 Especificações técnicas

![Especificações técnicas](../resultados/eda/05_especificacoes_tecnicas.png)

As distribuições das especificações técnicas apresentaram semelhanças visuais entre treinamento e validação.

Entretanto, determinadas categorias possuem representação significativamente inferior às demais.

Essa condição caracteriza um risco potencial de viés de representação, que deverá ser investigado posteriormente por meio das métricas de desempenho do modelo em diferentes subgrupos.

## 8. Verificação de integridade

| Verificação | Resultado |
|---|---|
| Existência dos nove arquivos CSV | Confirmada |
| Presença das colunas obrigatórias de treino e validação | Confirmada |
| Identificadores ausentes | 0 |
| IDs duplicados nos rótulos e especificações analisados | 0 |
| Veículos sem registros correspondentes | 0 |
| Sobreposição entre treinamento e validação | 0 |
| Conteúdo do teste acessado pelos scripts de EDA | Não |

As verificações realizadas indicam consistência estrutural dos conjuntos analisados.

A ausência de sobreposição de veículos entre treinamento e validação reduz o risco de vazamento de dados por compartilhamento de indivíduos entre esses conjuntos.

A separação envolvendo o conjunto de teste e outros mecanismos de vazamento ainda deverão ser verificados.

## 9. Preparação dos dados executada

`src/preparar_labels.py` seleciona as últimas 15 leituras de cada veículo, preserva a ordem do arquivo, aplica *Forward Fill* dentro de cada veículo e preenche valores iniciais ainda ausentes com zero. O resultado é gravado em `data/scania_processado.npz`; os tensores de sensores têm tipo `float32`.

| Tensor | Dimensão |
|---|---:|
| `X_train` | `(23.550, 15, 105)` |
| `y_train` | `(23.550,)` |
| `X_val` | `(5.046, 15, 105)` |
| `y_val` | `(5.046,)` |

Distribuição dos rótulos gerados/validados:

| Classe | Treinamento | Validação |
|---|---:|---:|
| 0 | 21.288 | 4.910 |
| 1 | 31 | 16 |
| 2 | 70 | 14 |
| 3 | 167 | 30 |
| 4 | 1.994 | 76 |

Os tensores foram verificados como finitos após a imputação. As redes recebem as sequências; o baseline logístico utiliza o último passo das mesmas janelas e os mesmos rótulos. A normalização é ajustada somente com dados de treinamento e seus parâmetros são salvos em `models/scaler_params.npz` e `models/scaler_params_final.npz`.

## 10. Limitações conhecidas

- Desbalanceamento significativo entre as classes.
- Quantidade reduzida de exemplos em determinadas categorias.
- Anonimização do componente monitorado.
- Ausência de identificação física das variáveis operacionais.
- Intervalos irregulares entre leituras.
- Presença de valores ausentes.
- Censura temporal dos veículos sem reparo observado.
- Possível viés relacionado às configurações técnicas dos veículos.
- Generalização para outras frotas ainda não comprovada.

O modelo desenvolvido constitui um protótipo acadêmico de apoio à manutenção preditiva, não substituindo avaliações técnicas realizadas por profissionais especializados.

## 11. Resultados experimentais na validação

O custo é calculado com a matriz de custos Scania; as demais métricas são apresentadas para contextualizar os falsos alarmes e as falhas detectadas.

| Modelo | Custo Scania | F1 macro | Recall risco | Recall classe 4 | Falsos alarmes |
|---|---:|---:|---:|---:|---:|
| Regressão logística | 49.637 | 0,1746 | 42,65% | 30,26% | 31,04% |
| CNN-GRU (argmax) | 54.954 | 0,2094 | 5,15% | 7,89% | 1,96% |
| CNN-GRU + deltas (decisão sensível a custo) | 42.358 | 0,1364 | 70,59% | 73,68% | 52,44% |
| CNN-BiGRU (calibrado + custo) | **36.666** | 0,1604 | 68,38% | 72,37% | 39,98% |
| ResNet1D + Self-Attention (calibrado + custo) | 37.807 | 0,1342 | 80,15% | 82,89% | 55,23% |

O menor custo observado foi da CNN-BiGRU calibrada. O modelo ainda gera falsos alarmes em 39,98% dos veículos da classe 0. A decisão sensível a custo da CNN-GRU simples marcou quase todos os veículos como críticos, reduzindo pouco o custo em relação ao baseline sempre classe 4; por isso, custo deve ser interpretado junto às outras métricas. A acurácia isolada é inadequada devido ao desbalanceamento.

O pipeline avançado estima calibração com rótulos da validação e treina com *early stopping* também monitorado na validação. Os resultados são de desenvolvimento e não uma estimativa independente de generalização. O conteúdo do conjunto de teste permaneceu reservado.

O comparativo completo está em `resultados/comparativo_modelos.csv`; curvas de aprendizado, matriz de custo, XAI e auditoria por especificação estão em `resultados/otimizacao_dl/`.

## 12. Reprodutibilidade

A preparação e os experimentos foram executados localmente utilizando Python 3.12.10 e as bibliotecas registradas no arquivo `requirements.txt`.

Para reproduzir as análises:

```bash
python src/verificar_dataset.py
python src/analise_exploratoria.py
python src/preparar_labels.py
python src/baseline.py
python src/treinar_scania.py
python src/otimizar_custo.py
python src/modelo_final_scania.py
python src/pipeline_avancado_scania.py
python src/consolidar_resultados.py
```

Os tensores preparados são salvos em `data/scania_processado.npz`; gráficos e tabelas são armazenados em `resultados/`.

O conjunto de teste deverá permanecer reservado para a avaliação definitiva do modelo selecionado.

## 13. Referências

SCANIA CV AB; STOCKHOLM UNIVERSITY. SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance. Versão 3, 2025.

Disponível em:
https://researchdata.se/en/catalogue/dataset/2024-34/3

DOI:
https://doi.org/10.5878/bnh5-ka77

KHARAZIAN, Z. et al. SCANIA Component X dataset: a real-world multivariate time series dataset for predictive maintenance. Scientific Data, v. 12, artigo 493, 2025.

DOI:
https://doi.org/10.1038/s41597-025-04802-6

Resultados experimentais: análise exploratória e experimentos realizados pelo Grupo 5, UC13, SENAC Mato Grosso, em 09/12/2026.
