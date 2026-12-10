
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

Os resultados indicaram percentuais inferiores a 1% de valores ausentes por atributo nos conjuntos analisados.

| Grupo de atributos | Treinamento | Validação |
|---|---:|---:|
| 291 | 0,8578% | 0,8077% |
| 459 | 0,7442% | 0,7119% |

![Valores ausentes](../resultados/eda/03_valores_ausentes.png)

A ausência de valores deverá ser tratada considerando a estrutura temporal das leituras e a separação entre os veículos.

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

## 9. Estratégia de preparação dos dados

Com base nos resultados da análise exploratória, serão avaliadas as seguintes estratégias:

- Ordenação das leituras por veículo e passo temporal.
- Tratamento dos valores ausentes.
- Normalização utilizando parâmetros obtidos exclusivamente no treinamento.
- Engenharia de atributos temporais.
- Construção de sequências operacionais.
- Tratamento do desbalanceamento das classes.
- Preservação da separação oficial entre treinamento, validação e teste.

A adequação dessas estratégias deverá ser confirmada experimentalmente.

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

## 11. Métricas propostas

O desempenho dos modelos será avaliado considerando:

- Custo Scania.
- Recall por classe.
- Precision por classe.
- F1-Score macro.
- Matriz de confusão.
- Taxa de falsos positivos.
- Acurácia como métrica complementar.

O Custo Scania será utilizado como principal indicador de avaliação, considerando as diferentes penalidades associadas aos erros de classificação.

## 12. Reprodutibilidade

A análise exploratória foi executada localmente utilizando Python 3.11.2 e as bibliotecas registradas no arquivo `requirements.txt`.

Para reproduzir as análises:

```bash
python src/verificar_dataset.py
python src/analise_exploratoria.py
```

Os gráficos e tabelas são armazenados no diretório `resultados/eda`.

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

Resultados experimentais: análise exploratória realizada pelo Grupo 5, UC13, SENAC Mato Grosso, em 04/12/2026.
