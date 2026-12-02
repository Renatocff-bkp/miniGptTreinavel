# Limitações e qualidade esperada

O TinyGPT foi feito para **entender** como um modelo de linguagem funciona, não para substituir um. Este documento diz com franqueza o que esperar dele, com números medidos no checkpoint incluído (`artifacts/tinygpt.json`).

## Resumo

| Aspecto | TinyGPT (preset default) | Ordem de grandeza de um LLM comercial |
| --- | --- | --- |
| Parâmetros | ~113 mil | dezenas a centenas de bilhões |
| Texto de treino | ~22 mil caracteres (≈ 10 páginas) | trilhões de tokens |
| Janela de contexto | 64 caracteres (≈ 10 palavras) | dezenas a centenas de milhares de tokens |
| Vocabulário | 69 caracteres | 50 mil a 250 mil tokens |
| Tempo de treino | ~5 min em CPU (8 threads) | semanas em milhares de GPUs |
| Loss de validação | {{VAL_LOSS}} (perplexidade {{VAL_PPL}}) | muito menor, em tokens bem maiores |

## 1. Tamanho do modelo e qualidade do texto

**O que ele faz bem**

- Aprende a ortografia do português: sílabas, acentos, terminações como `-ção`, `-mente`, espaços e pontuação nos lugares certos.
- Aprende palavras e expressões frequentes do corpus ("o modelo", "a atenção", "Era uma vez", "Pergunta:/Resposta:").
- Reproduz o **formato** dos documentos: depois de `Pergunta: ...?\nResposta:` ele começa uma resposta; depois de "Era uma vez" ele narra.

**O que ele não faz**

- **Não entende** o que escreve. Ele só aprendeu quais caracteres costumam vir depois de outros. Não há conhecimento, raciocínio nem intenção.
- **Não responde perguntas de forma confiável.** O formato sai certo; o conteúdo, não.
- **Inventa palavras** quando a confiança cai (por exemplo, "probabilidação"). Isso é esperado de um modelo por caracteres com pouco dado: ele combina pedaços de palavras que viu.
- **Perde coerência** depois de uma ou duas frases.

Exemplo real (prompt em negrito, temperatura 0,8):

> {{SAMPLE}}

A frase parece português, tem palavras do corpus e estrutura de frase, mas não tem um significado consistente. Esse é o nível de qualidade esperado para este tamanho.

## 2. Janela de contexto

O modelo só enxerga os **64 últimos caracteres** (cerca de 10 palavras). Tudo que veio antes é descartado antes de cada previsão (`AutoregressiveGenerator.ts`). Consequências:

- Em textos longos, ele esquece o assunto do começo e pode mudar de tema no meio do parágrafo.
- Prompts maiores que 64 caracteres são cortados: só o final é usado.
- Aumentar a janela (`--context 128`) dobra o custo da atenção e exige mais dados para aprender a usar o contexto extra.

O tokenizador BPE ajuda nesse ponto: como cada token cobre em média ~2 caracteres, a mesma janela de 64 tokens enxerga ~130 caracteres.

## 3. Overfitting

Com tão pouco texto, o modelo consegue decorar o corpus. O treino mostra isso com clareza (curva completa em [EXPERIMENTOS.md](EXPERIMENTOS.md)):

| Passo | Loss treino | Loss validação | Gap |
| ---: | ---: | ---: | ---: |
{{GAP_TABLE}}

Até uns 500 passos, treino e validação caem juntos: o modelo aprende padrões gerais. Depois a loss de treino continua caindo mais rápido que a de validação, e o **gap cresce**: parte do que ele aprende passa a ser específico do texto de treino. Medido em todo o corpus com `npm run evaluate`, o gap final é {{EVAL_GAP}}.

**Proteções implementadas**

| Técnica | Onde | Efeito |
| --- | --- | --- |
| Divisão por parágrafo inteiro | `CorpusSplitter.ts` | A validação é texto realmente inédito, sem vazamento parcial. |
| Dropout de 10% | `Dropout.ts` | O modelo não pode depender de um único caminho interno. |
| Weight decay (AdamW) | `AdamW.ts` | Puxa os pesos para valores pequenos, reduzindo memorização. |
| Early stopping | `EarlyStopping.ts` | Para o treino quando a validação não melhora em 6 avaliações. |
| Melhor checkpoint | `TrainModel.ts` | O arquivo salvo é o de menor loss de validação, não o último. |

**Riscos que continuam existindo**

- O conjunto de validação tem só ~2.200 caracteres, então a medida de validação oscila; diferenças pequenas entre experimentos (menos de 0,02) não são significativas.
- Com treino longo, o modelo pode **repetir trechos literais do corpus**. Num corpus corporativo real, isso significa que o checkpoint pode vazar informação de treino. Não treine com dados sensíveis se for compartilhar os artefatos.

## 4. Dados

- O corpus é pequeno e de um domínio estreito. O modelo só sabe escrever sobre os assuntos dos cinco documentos.
- Caracteres que não existem no corpus (emojis, letras de outros alfabetos, alguns símbolos) não existem no vocabulário. O `generate` avisa e os ignora.
- O modelo aprende também os vieses e erros do texto de treino. Ele não tem nenhum filtro de conteúdo.

## 5. Desempenho

- Implementação didática em TypeScript, em CPU, com `Float64Array` e laços explícitos. Não há GPU, SIMD nem bibliotecas otimizadas.
- A multiplicação de matrizes chega a cerca de 1 GFLOP/s por thread. Por isso o treino é paralelizado em worker threads; em uma máquina com 4 núcleos, o preset `default` leva por volta de 12 a 15 minutos. O preset `quick` treina em menos de 1 minuto para demonstração.
- Os modelos maiores (`--preset large`) ficam lentos rapidamente: o custo cresce com o quadrado da dimensão e linearmente com camadas e contexto.

## 6. Quando usar outra coisa

| Necessidade | Recomendação |
| --- | --- |
| Entender tokens, embeddings, atenção, loss e treino | **TinyGPT** (este projeto) |
| Respostas corretas sobre documentos da empresa | Um LLM via API combinado com busca nos documentos (RAG) |
| Estilo e vocabulário próprios em produção | Ajuste fino (fine-tuning) de um modelo pré-treinado |
| Dados que não podem sair da empresa | Modelos abertos pré-treinados executados localmente |

O que o TinyGPT ensina vale para todos esses casos: a mesma sequência token → embedding → atenção → logits → softmax → sorteio acontece dentro de qualquer GPT, só que em escala muito maior.
