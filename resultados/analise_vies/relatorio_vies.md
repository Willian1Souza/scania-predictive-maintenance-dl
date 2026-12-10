# Analise de vies - Scania Component X

## Metodologia

Analise descritiva das previsoes congeladas do teste oficial.
Os subgrupos foram definidos pelas especificacoes Spec_0 a Spec_7.
A metrica principal e o recall de risco, considerando classes 1 a 4.
Adotou-se um minimo exploratorio de 20 casos positivos por categoria para comparar recall.

## Resultados gerais

- Veiculos: 5045
- Recall de risco: 65.49%
- Taxa de falsos positivos: 43.67%
- Subgrupos analisados: 88
- Subgrupos com suporte minimo: 13

## Diferencas observadas

- Spec_5: Cat1 apresentou recall de 56.52%, enquanto Cat0 apresentou 65.45%. Diferenca de 8.93 pontos percentuais.
- Spec_3: Cat1 apresentou recall de 60.00%, enquanto Cat0 apresentou 66.99%. Diferenca de 6.99 pontos percentuais.
- Spec_7: Cat0 apresentou recall de 64.29%, enquanto Cat4 apresentou 70.00%. Diferenca de 5.71 pontos percentuais.
- Spec_6: Cat0 apresentou recall de 62.32%, enquanto Cat1 apresentou 62.79%. Diferenca de 0.47 pontos percentuais.

## Possiveis causas

Desbalanceamento entre categorias, menor representatividade no treinamento e diferencas nos padroes operacionais podem contribuir para as disparidades. Essas hipoteses nao foram confirmadas causalmente.

## Mitigacao proposta

Investigar a representatividade dos subgrupos no treinamento, avaliar estrategias de balanceamento e monitorar o desempenho por configuracao em dados independentes.

## Limitacoes

As especificacoes sao anonimizadas e os subgrupos podem se sobrepor. Amostras pequenas produzem estimativas instaveis.
O suporte minimo adotado nao garante significancia estatistica.
As diferencas observadas nao comprovam vies sistematico.
Nenhum ajuste ou retreinamento foi realizado apos o teste.