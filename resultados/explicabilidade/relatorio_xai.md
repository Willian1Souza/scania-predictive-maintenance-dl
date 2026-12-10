# Explicabilidade Local - CNN-BiGRU

## Metodologia

Foram selecionados tres acertos e tres erros das previsoes registradas no teste oficial.

Em cada categoria foi escolhido o veiculo com menor identificador, evitando selecao baseada na magnitude das explicacoes.

A tecnica utilizada foi perturbacao local por atributo, substituindo sua trajetoria pela mediana do treinamento e recalculando os deltas temporais correspondentes.

A rede neural, a normalizacao, a calibracao e a matriz de custos permaneceram congeladas.

Impactos positivos indicam que a perturbacao reduziu a vantagem da decisao original sobre a segunda melhor alternativa original.

Impactos negativos indicam o efeito contrario.

## Casos analisados

### Acerto 1 - Operacao normal

- Veiculo: 7
- Classe real: 0
- Classe prevista: 0
- Custo observado: 0.00
- Margem original: 1.7985
- Candidatos da categoria: 2762
- Atributos que alteraram a decisao: 2

**Probabilidades calibradas:**

- Classe 0: 98.22%
- Classe 1: 0.20%
- Classe 2: 0.08%
- Classe 3: 0.05%
- Classe 4: 1.44%

**Atributos de maior influencia local:**

| Atributo | Impacto na margem | Classe apos perturbacao |
|---|---:|---:|
| 397_22 | 4.1277 | 4 |
| time_step | 3.4902 | 4 |
| 272_3 | -2.2038 | 0 |
| 397_35 | -2.0060 | 0 |
| 397_21 | -1.5531 | 0 |

O atributo 397_22 apresentou a maior sensibilidade local entre os atributos investigados.

A perturbacao desse atributo alterou a classe recomendada pelo modelo.
A previsao coincidiu com a classe real, mas isso nao comprova que os atributos utilizados tenham relacao causal com a falha.

### Acerto 2 - Alerta avancado

- Veiculo: 29318
- Classe real: 3
- Classe prevista: 3
- Custo observado: 0.00
- Margem original: 0.0306
- Candidatos da categoria: 1
- Atributos que alteraram a decisao: 53

**Probabilidades calibradas:**

- Classe 0: 96.52%
- Classe 1: 0.41%
- Classe 2: 1.74%
- Classe 3: 0.83%
- Classe 4: 0.51%

**Atributos de maior influencia local:**

| Atributo | Impacto na margem | Classe apos perturbacao |
|---|---:|---:|
| 397_6 | 1.2446 | 4 |
| time_step | 0.5134 | 4 |
| 837_0 | 0.4204 | 4 |
| 459_11 | 0.3591 | 4 |
| 459_17 | 0.3410 | 4 |

O atributo 397_6 apresentou a maior sensibilidade local entre os atributos investigados.

A perturbacao desse atributo alterou a classe recomendada pelo modelo.
A previsao coincidiu com a classe real, mas isso nao comprova que os atributos utilizados tenham relacao causal com a falha.

### Acerto 3 - Maior urgencia

- Veiculo: 1673
- Classe real: 4
- Classe prevista: 4
- Custo observado: 0.00
- Margem original: 2.6266
- Candidatos da categoria: 39
- Atributos que alteraram a decisao: 0

**Probabilidades calibradas:**

- Classe 0: 95.64%
- Classe 1: 0.86%
- Classe 2: 0.94%
- Classe 3: 0.74%
- Classe 4: 1.83%

**Atributos de maior influencia local:**

| Atributo | Impacto na margem | Classe apos perturbacao |
|---|---:|---:|
| 459_16 | -1.1145 | 4 |
| time_step | -0.6266 | 4 |
| 158_9 | 0.3511 | 4 |
| 837_0 | -0.3242 | 4 |
| 397_13 | -0.2878 | 4 |

O atributo 459_16 apresentou a maior sensibilidade local entre os atributos investigados.

A perturbacao desse atributo alterou a margem de custo, mas preservou a classe recomendada.
A previsao coincidiu com a classe real, mas isso nao comprova que os atributos utilizados tenham relacao causal com a falha.

### Erro 1 - Falso alarme

- Veiculo: 1
- Classe real: 0
- Classe prevista: 4
- Custo observado: 10.00
- Margem original: 7.0641
- Candidatos da categoria: 2023
- Atributos que alteraram a decisao: 0

**Probabilidades calibradas:**

- Classe 0: 94.15%
- Classe 1: 1.02%
- Classe 2: 0.34%
- Classe 3: 0.46%
- Classe 4: 4.03%

**Atributos de maior influencia local:**

| Atributo | Impacto na margem | Classe apos perturbacao |
|---|---:|---:|
| 837_0 | -4.9195 | 4 |
| 167_9 | -4.1831 | 4 |
| 397_32 | -2.3311 | 4 |
| 666_0 | -2.3082 | 4 |
| 158_9 | 2.1353 | 4 |

O atributo 837_0 apresentou a maior sensibilidade local entre os atributos investigados.

A perturbacao desse atributo alterou a margem de custo, mas preservou a classe recomendada.
O modelo recomendou uma intervencao para um veiculo da classe zero, caracterizando um falso alarme.

### Erro 2 - Risco nao detectado

- Veiculo: 1502
- Classe real: 4
- Classe prevista: 0
- Custo observado: 500.00
- Margem original: 4.3618
- Candidatos da categoria: 20
- Atributos que alteraram a decisao: 0

**Probabilidades calibradas:**

- Classe 0: 98.74%
- Classe 1: 0.15%
- Classe 2: 0.12%
- Classe 3: 0.09%
- Classe 4: 0.91%

**Atributos de maior influencia local:**

| Atributo | Impacto na margem | Classe apos perturbacao |
|---|---:|---:|
| time_step | 2.7709 | 0 |
| 459_19 | 1.3415 | 0 |
| 459_12 | 1.0981 | 0 |
| 459_3 | 0.7533 | 0 |
| 397_26 | -0.7465 | 0 |

O atributo time_step apresentou a maior sensibilidade local entre os atributos investigados.

A perturbacao desse atributo alterou a margem de custo, mas preservou a classe recomendada.
O modelo nao recomendou uma intervencao apesar da existencia de risco. Esse erro pode provocar custos elevados.

### Erro 3 - Urgencia superestimada

- Veiculo: 4448
- Classe real: 2
- Classe prevista: 4
- Custo observado: 8.00
- Margem original: 0.3913
- Candidatos da categoria: 10
- Atributos que alteraram a decisao: 30

**Probabilidades calibradas:**

- Classe 0: 97.70%
- Classe 1: 0.25%
- Classe 2: 0.12%
- Classe 3: 0.30%
- Classe 4: 1.64%

**Atributos de maior influencia local:**

| Atributo | Impacto na margem | Classe apos perturbacao |
|---|---:|---:|
| 397_6 | -8.9789 | 4 |
| 459_14 | -7.6991 | 4 |
| time_step | -5.2059 | 4 |
| 397_25 | 3.1949 | 0 |
| 272_6 | -3.0467 | 4 |

O atributo 397_6 apresentou a maior sensibilidade local entre os atributos investigados.

A perturbacao desse atributo alterou a margem de custo, mas preservou a classe recomendada.
O modelo detectou risco, mas atribuiu uma classe de urgencia incorreta.

## Investigacao de atalhos e limitacoes

Os atributos sao anonimizados, impossibilitando uma interpretacao mecanica direta de todos eles.

A importancia local demonstra sensibilidade do modelo, nao causalidade.

A perturbacao pode gerar combinacoes de atributos pouco realistas devido a correlacoes entre as variaveis operacionais.

Uma influencia elevada de time_step pode indicar dependencia da idade operacional e merece investigacao adicional.

Os seis casos ilustram diferentes tipos de decisao, mas nao representam estatisticamente todo o conjunto de teste.

Nenhum resultado desta analise foi utilizado para reajustar o modelo.