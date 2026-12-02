# Relatório de treino do TinyGPT

Gerado em 2026-12-02T23:40:36.649Z pelo comando `npm run train`.

## Resumo

| Métrica | Valor |
| --- | --- |
| Tokenizador | char |
| Vocabulário (N classes) | 69 |
| Parâmetros treináveis | 113.093 |
| Tokens de treino / validação | 21.703 / 2.200 |
| Loss de referência ln(N) | 4.2341 |
| Melhor loss de validação | 1.6832 (passo 1900) |
| Loss de treino nesse passo | 1.3270 |
| Perplexidade de validação | 5.38 |
| Passos executados | 2000 de 2000 |
| Duração | 305.5 s |

## Hiperparâmetros

| Grupo | Configuração |
| --- | --- |
| Arquitetura | contexto=64, dim=64, cabeças=4, camadas=2, ffn=4x, dropout=0.1, seed=42 |
| Tokenizador | tipo=char |
| Otimização | AdamW, lr=0.003, lr mínimo=0.0003, warmup=100, batch=16, weight decay=0.05, clip=1 |
| Avaliação | a cada 100 passos, 48 janelas, paciência=6 |

## Curva de loss

| Passo | Loss treino | Loss validação | Gap | LR | Melhor? |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 0 | 4.2470 | 4.2538 | 0.0068 | 0.00e+0 | ✔ |
| 100 | 2.3351 | 2.3372 | 0.0021 | 3.00e-3 | ✔ |
| 200 | 2.2398 | 2.2575 | 0.0177 | 2.98e-3 | ✔ |
| 300 | 2.1519 | 2.1975 | 0.0456 | 2.93e-3 | ✔ |
| 400 | 2.0587 | 2.1118 | 0.0531 | 2.84e-3 | ✔ |
| 500 | 1.9918 | 2.0368 | 0.0450 | 2.72e-3 | ✔ |
| 600 | 1.8992 | 1.9722 | 0.0730 | 2.57e-3 | ✔ |
| 700 | 1.8211 | 1.9455 | 0.1244 | 2.39e-3 | ✔ |
| 800 | 1.7570 | 1.8993 | 0.1424 | 2.19e-3 | ✔ |
| 900 | 1.7097 | 1.8592 | 0.1495 | 1.98e-3 | ✔ |
| 1000 | 1.6295 | 1.8144 | 0.1849 | 1.76e-3 | ✔ |
| 1100 | 1.5801 | 1.7890 | 0.2089 | 1.54e-3 | ✔ |
| 1200 | 1.5522 | 1.7841 | 0.2319 | 1.32e-3 | ✔ |
| 1300 | 1.5133 | 1.7526 | 0.2393 | 1.11e-3 | ✔ |
| 1400 | 1.4776 | 1.7226 | 0.2450 | 9.13e-4 | ✔ |
| 1500 | 1.4335 | 1.7116 | 0.2781 | 7.37e-4 | ✔ |
| 1600 | 1.3981 | 1.7039 | 0.3058 | 5.86e-4 | ✔ |
| 1700 | 1.3635 | 1.6836 | 0.3202 | 4.64e-4 | ✔ |
| 1800 | 1.3373 | 1.6887 | 0.3514 | 3.74e-4 |  |
| 1900 | 1.3270 | 1.6832 | 0.3562 | 3.19e-4 | ✔ |
| 2000 | 1.3153 | 1.6902 | 0.3749 | 3.00e-4 |  |

## Amostras geradas pelo melhor checkpoint

**Prompt:** `A atenção permite`

```text
A atenção permite do tokens o modelo atokens. A enscreve o começo e próximo de um emporta prarte aprecidam provar partendes e de antregranizar o probabilidação. Depois aparte a 
```

**Prompt:** `O embedding de um token`

```text
O embedding de um token modelo sem ais conviar a e linfica das de e o treino.
```

**Prompt:** `Era uma vez`

```text
Era uma vez um procabilidade a descrever o token consereta a pertóxima a proveltar em quando entro.
```
