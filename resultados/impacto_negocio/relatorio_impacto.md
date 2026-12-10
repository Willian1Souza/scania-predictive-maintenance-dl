# Impacto de negocio - Scania Component X

## Metodologia

Foram utilizadas as previsoes congeladas dos 5.045 veiculos do teste oficial e a matriz de custos do projeto.

O cenario sem IA assume a previsao constante da classe 0.
Trata-se de uma referencia simulada, e nao de uma politica de manutencao real observada.

## Regra de decisao

O modelo seleciona a classe que minimiza o custo esperado, calculado a partir das probabilidades calibradas e da matriz de custos.
A regra foi definida antes da avaliacao final.
Nao existe um unico limiar binario fixo.

## Premissas dos cenarios

- Pessimista: custos de subestimacao reduzidos em 25% e custos de superestimacao aumentados em 25%.
- Realista: matriz de custos original.
- Otimista: custos de subestimacao aumentados em 25% e custos de superestimacao reduzidos em 25%.

## Resultados

### Pessimista

- Custo sem IA: 42075.00
- Custo com IA: 41946.25
- Economia: 128.75
- Reducao: 0.31%

### Realista

- Custo sem IA: 56100.00
- Custo com IA: 41557.00
- Economia: 14543.00
- Reducao: 25.92%

### Otimista

- Custo sem IA: 70125.00
- Custo com IA: 41167.75
- Economia: 28957.25
- Reducao: 41.29%

## Ganhos por acerto

- Classe 0: 0.00 unidades de custo evitadas por acerto, em relacao a classe 0.
- Classe 1: 200.00 unidades de custo evitadas por acerto, em relacao a classe 0.
- Classe 2: 300.00 unidades de custo evitadas por acerto, em relacao a classe 0.
- Classe 3: 400.00 unidades de custo evitadas por acerto, em relacao a classe 0.
- Classe 4: 500.00 unidades de custo evitadas por acerto, em relacao a classe 0.

## Limitacoes

Os custos representam unidades da matriz Scania, nao reais.
Os fatores de 25% sao hipoteses de sensibilidade, nao estimativas financeiras verificadas.
O cenario realista corresponde apenas a matriz original.
Nao foram considerados custos de implantacao e operacao.
As decisoes originais foram mantidas em todos os cenarios.
Nenhum modelo foi retreinado ou recalibrado.