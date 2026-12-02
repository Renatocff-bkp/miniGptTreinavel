# TinyGPT: um mini GPT treinável e auditável

Micro-Capstone do Módulo 05, Disciplina 02 da pós-graduação em Engenharia de IA.

O TinyGPT é um modelo de linguagem no estilo GPT escrito do zero em **TypeScript puro**, sem PyTorch, TensorFlow nem qualquer biblioteca de machine learning. Ele lê um corpus de texto próprio, aprende a prever o próximo caractere e depois **gera continuações de texto** a partir de um começo que você digita.

O objetivo é que uma equipe consiga abrir cada arquivo e entender, conta por conta, o que acontece dentro de um LLM: tokenização, embeddings, atenção causal, cross-entropy, retropropagação, otimização e geração.

```text
> npm run generate -- --prompt "Era uma vez"

{{README_SAMPLE}}
```

---

## Sumário

1. [O que o projeto entrega](#1-o-que-o-projeto-entrega)
2. [Instalação passo a passo](#2-instalação-passo-a-passo)
3. [Primeiros passos em 2 minutos](#3-primeiros-passos-em-2-minutos)
4. [Guia de comandos](#4-guia-de-comandos)
5. [Resultados do modelo incluído](#5-resultados-do-modelo-incluído)
6. [Estrutura do projeto](#6-estrutura-do-projeto)
7. [Testes e qualidade](#7-testes-e-qualidade)
8. [Solução de problemas](#8-solução-de-problemas)
9. [Documentação detalhada](#9-documentação-detalhada)

---

## 1. O que o projeto entrega

### Requisitos do desafio

| Requisito | Onde está | Como verificar |
| --- | --- | --- |
| Preparar corpus/dataset de texto | `data/raw/` (5 documentos originais em português) e `PrepareCorpus` | `npm run prepare-data` |
| Tokenização | `CharTokenizer` (caracteres) e `BpeTokenizer` (Byte Pair Encoding) | `npm run inspect`, `npm run train -- --tokenizer bpe` |
| Embeddings | `TokenEmbedding` + `PositionalEmbedding` | seção 2 do `npm run inspect` |
| Atenção | `CausalSelfAttention` (multi-cabeça, máscara causal) | seção 3 do `npm run inspect` |
| Treino com loss multiclasse | `crossEntropy` sobre N classes (N = tamanho do vocabulário), comparada com ln(N) | `npm run train`, `npm run evaluate` |
| Geração via CLI | `GenerateText` + comando `generate` (com modo interativo) | `npm run generate`, `npm run chat` |
| Documentar arquitetura e limitações | `docs/` | [ARQUITETURA](docs/ARQUITETURA.md), [COMO-FUNCIONA](docs/COMO-FUNCIONA.md), [LIMITACOES](docs/LIMITACOES.md) |

### Entregáveis

| Entregável | Local |
| --- | --- |
| Código do TinyGPT / mini Transformer | `src/domain/` (modelo) e `src/application/` (casos de uso) |
| Dataset de treino | `data/raw/` (original) e `data/processed/` (normalizado e dividido) |
| Artefatos do modelo | `artifacts/tinygpt.json` (checkpoint), `artifacts/tinygpt-report.md` (relatório), `artifacts/tinygpt-history.csv` (curva de loss), mais a variante `artifacts/tinygpt-bpe.*` |
| Interface simples de geração | CLI: `npm run generate`, `npm run chat` |
| Documentação do fluxo token → embedding → atenção → decode | [docs/COMO-FUNCIONA.md](docs/COMO-FUNCIONA.md) e o comando `npm run inspect` |

### Além do pedido

- Transformer completo no estilo GPT-2: 2 blocos, 4 cabeças de atenção, LayerNorm, conexões residuais, feed forward, dropout.
- Treino moderno: AdamW, warmup + decaimento em cosseno, clipping de gradiente, **early stopping** e salvamento do melhor checkpoint.
- **Treino paralelo** em worker threads, com resultado idêntico ao treino em uma thread.
- Comando `inspect` que mostra, para qualquer frase, os ids, os vetores de embedding, os tokens mais parecidos, um mapa de atenção por cabeça e as probabilidades do próximo token.
- Comando `evaluate` com loss, perplexidade, bits por token e acerto top-1, comparados com duas referências.
- Dois tokenizadores (caracteres e BPE) atrás da mesma interface.
- 51 testes automatizados, incluindo **verificação numérica de todos os gradientes** e prova de que a máscara causal impede olhar o futuro.
- Arquitetura em camadas (domínio, aplicação, infraestrutura, interface) com portas e adaptadores.

---

## 2. Instalação passo a passo

### 2.1. Requisitos

| Ferramenta | Versão | Observação |
| --- | --- | --- |
| **Node.js** | **22 LTS** (testado com 22.15.1) ou 24 LTS | Obrigatório. Versões abaixo de 22 não são suportadas. |
| npm | 10 ou superior | Já vem junto com o Node.js. |
| Sistema operacional | Windows 10/11, macOS ou Linux | Qualquer um. |
| Hardware | Qualquer computador; mais núcleos = treino mais rápido | Não precisa de GPU nem de internet depois da instalação. |

Não é preciso instalar Python, TypeScript global nem nenhuma outra ferramenta.

### 2.2. Instalar o Node.js

Se você já tem o Node.js 22 ou mais novo, pule para a seção 2.3. Para conferir, abra um terminal e digite:

```powershell
node --version
```

Se aparecer `v22.x.x` ou maior, está tudo certo. Se der erro ou mostrar uma versão menor:

**Windows**

1. Acesse <https://nodejs.org/pt> e baixe a versão **LTS** (botão verde).
2. Execute o instalador e clique em "Next" até o fim, mantendo as opções padrão.
3. Feche e abra de novo o terminal (PowerShell ou Prompt de Comando) e rode `node --version`.

Alternativa pelo terminal (Windows 10/11):

```powershell
winget install OpenJS.NodeJS.LTS
```

**macOS**

Baixe o instalador LTS em <https://nodejs.org/pt>, ou use o Homebrew:

```bash
brew install node@22
```

**Linux (Ubuntu/Debian)**

```bash
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt-get install -y nodejs
```

> Usa o **nvm**? O projeto tem um arquivo `.nvmrc`; basta rodar `nvm use` na pasta do projeto.

### 2.3. Abrir o terminal na pasta do projeto

- **Windows**: abra a pasta do projeto no Explorador de Arquivos, clique na barra de endereço, digite `powershell` e pressione Enter.
- **macOS**: clique com o botão direito na pasta e escolha "Novo Terminal na Pasta".
- **Linux**: clique com o botão direito dentro da pasta e escolha "Abrir no terminal".
- **VS Code**: abra a pasta e use o menu *Terminal → Novo Terminal*.

Todos os comandos abaixo devem ser executados **na pasta raiz do projeto** (a que contém o arquivo `package.json`).

### 2.4. Instalar as dependências

```powershell
npm install
```

Isso baixa só três ferramentas de desenvolvimento (`tsx` para executar TypeScript, `typescript` para checar tipos e `prettier` para formatação), cerca de 30 MB. O modelo em si não usa nenhuma biblioteca externa.

> **Windows: erro "a execução de scripts foi desabilitada neste sistema"?** O PowerShell bloqueia o `npm` por padrão em algumas máquinas. Escolha uma das soluções:
> - use `npm.cmd` no lugar de `npm` (exemplo: `npm.cmd install`, `npm.cmd run train`); ou
> - libere scripts para o seu usuário, uma única vez:
>   ```powershell
>   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
>   ```

### 2.5. Conferir se está tudo funcionando

```powershell
npm run check
```

Esse comando verifica os tipos e roda os 51 testes. No final deve aparecer `pass 51` e `fail 0`.

---

## 3. Primeiros passos em 2 minutos

O projeto já vem com um modelo treinado em `artifacts/tinygpt.json`. Você pode gerar texto imediatamente:

```powershell
npm run generate -- --prompt "A atenção permite"
```

> Os dois traços (`--`) separam as opções do npm das opções do TinyGPT. Eles são obrigatórios sempre que você passar opções.

Converse com o modelo no modo interativo (digite um começo de frase e pressione Enter; digite `sair` para encerrar):

```powershell
npm run chat
```

Veja por dentro o que o modelo faz com uma frase:

```powershell
npm run inspect -- --prompt "O embedding de um token"
```

Quer treinar do zero? O fluxo completo é:

```powershell
npm run prepare-data
npm run train:quick
npm run generate -- --prompt "Era uma vez"
```

O `train:quick` termina em menos de um minuto. Para o modelo de melhor qualidade, use `npm run train` (cerca de 5 minutos com 8 threads; mais em máquinas com menos núcleos). O treino **substitui** `artifacts/tinygpt.json`.

---

## 4. Guia de comandos

Todos os comandos têm atalho no `package.json`. A ajuda completa aparece com:

```powershell
npm run help
```

| Comando | O que faz |
| --- | --- |
| `npm run prepare-data` | Normaliza os textos de `data/raw/` e cria `data/processed/train.txt` e `validation.txt` |
| `npm run train` | Treina com o preset `default` e salva o melhor checkpoint |
| `npm run train:quick` | Treina um modelo menor em menos de 1 minuto |
| `npm run generate` | Gera a continuação de um texto |
| `npm run chat` | Modo interativo de geração |
| `npm run inspect` | Mostra token → embedding → atenção → decode para um prompt |
| `npm run evaluate` | Mede loss, perplexidade e acerto no treino e na validação |
| `npm run check` | Verificação de tipos + testes |
| `npm test` | Só os testes |
| `npm run typecheck` | Só a verificação de tipos |
| `npm run format` | Formata o código com Prettier |

### 4.1. `prepare-data`

```powershell
npm run prepare-data
npm run prepare-data -- --validation-every 5
```

| Opção | Padrão | Descrição |
| --- | --- | --- |
| `--validation-every <n>` | 10 | 1 a cada n parágrafos de cada documento vai para validação |

### 4.2. `train`

```powershell
npm run train
npm run train -- --preset quick
npm run train -- --tokenizer bpe --checkpoint artifacts/meu-bpe.json
npm run train -- --steps 3000 --layers 3 --embedding-dim 96 --heads 4
```

| Opção | Padrão (`default`) | Descrição |
| --- | --- | --- |
| `--preset <nome>` | `default` | `quick` (~40 s), `default` (~5 min) ou `large` (bem mais lento) |
| `--steps <n>` | 2000 | Número máximo de passos de otimização |
| `--batch-size <n>` | 16 | Janelas de texto por passo |
| `--learning-rate <x>` | 0.003 | Taxa de aprendizado máxima (AdamW) |
| `--context <n>` | 64 | Tamanho da janela de contexto, em tokens |
| `--embedding-dim <n>` | 64 | Tamanho de cada vetor de embedding |
| `--heads <n>` | 4 | Cabeças de atenção (precisa dividir `--embedding-dim`) |
| `--layers <n>` | 2 | Blocos transformer empilhados |
| `--dropout <x>` | 0.1 | Fração de valores desligados no treino |
| `--tokenizer <tipo>` | `char` | `char` (1 caractere = 1 token) ou `bpe` |
| `--bpe-vocab <n>` | 256 | Tamanho do vocabulário quando `--tokenizer bpe` |
| `--eval-interval <n>` | 100 | A cada quantos passos medir treino e validação |
| `--patience <n>` | 6 | Avaliações sem melhora antes da parada antecipada |
| `--seed <n>` | 42 | Semente; mesma semente = mesmo resultado |
| `--workers <n>` | núcleos − 1 (máx. 8) | Threads que calculam gradientes em paralelo |
| `--checkpoint <arquivo>` | `artifacts/tinygpt.json` | Onde salvar o modelo |

Durante o treino, cada linha mostra a loss de treino, a de validação, a diferença entre elas (gap, sinal de overfitting quando cresce), a taxa de aprendizado e o tempo decorrido. Ao final são gerados:

- `artifacts/<nome>.json`: checkpoint (configuração + vocabulário + pesos);
- `artifacts/<nome>-report.md`: relatório com hiperparâmetros, curva de loss e amostras de texto;
- `artifacts/<nome>-history.csv`: curva de loss para abrir no Excel ou Google Sheets.

### 4.3. `generate` e `chat`

```powershell
npm run generate -- --prompt "Era uma vez"
npm run generate -- -p "Pergunta: O que é um token?\nResposta:" --temperature 0.5
npm run generate -- -p "O modelo" --temperature 1.2 --top-k 0 --max-tokens 400 --stop ""
npm run generate -- -p "A empresa" --checkpoint artifacts/tinygpt-bpe.json --stats
npm run chat
```

| Opção | Padrão | Descrição |
| --- | --- | --- |
| `--prompt`, `-p <texto>` | `A atenção permite` | Início do texto. Use `\n` para quebra de linha. |
| `--temperature`, `-t <x>` | 0.8 | 0 = sempre o mais provável; maior que 1 = mais criativo e mais confuso |
| `--top-k <n>` | 12 | Sorteia só entre os n tokens mais prováveis (0 = todos) |
| `--max-tokens <n>` | 240 | Limite de tokens gerados |
| `--seed <n>` | 42 | Mesma semente + mesmo prompt = mesmo texto. Troque para variar. |
| `--stop <texto>` | `\n\n` | Para ao gerar este texto (fim de parágrafo). `""` desativa. |
| `--stats` | desligado | Mostra quantos tokens foram gerados e a confiança média |
| `--interactive`, `-i` | desligado | Modo conversa (é o que `npm run chat` usa) |
| `--checkpoint <arquivo>` | `artifacts/tinygpt.json` | Qual modelo usar |

Caracteres que não existem no vocabulário do modelo (emojis, por exemplo) são ignorados com um aviso.

### 4.4. `inspect`

```powershell
npm run inspect -- --prompt "O embedding de um token"
```

Mostra, em quatro seções, o caminho do texto dentro do modelo:

1. **Tokenização**: cada caractere e seu id.
2. **Embeddings**: os primeiros números do vetor de cada token e os tokens com vetor mais parecido.
3. **Atenção**: para cada camada e cabeça, um mapa de quanto o último token olha para cada token anterior.
4. **Decode**: os tokens mais prováveis para a próxima posição, com barras de probabilidade.

| Opção | Padrão | Descrição |
| --- | --- | --- |
| `--prompt`, `-p <texto>` | `A atenção permite` | Texto a inspecionar |
| `--top <n>` | 8 | Quantos candidatos mostrar na seção de decode |
| `--checkpoint <arquivo>` | `artifacts/tinygpt.json` | Qual modelo usar |

### 4.5. `evaluate`

```powershell
npm run evaluate
npm run evaluate -- --checkpoint artifacts/tinygpt-bpe.json
```

Percorre todo o texto de treino e de validação e mostra loss, perplexidade, bits por token e acerto top-1, ao lado de duas referências: o chute uniforme (ln N) e um modelo que só conhece a frequência de cada token. Se você treinou com outro corpus, rode `prepare-data` antes.

---

## 6. Estrutura do projeto

```text
.
├── src/
│   ├── domain/            matemática do modelo (sem I/O): tensor, camadas, TinyGPT, loss, otimizador, tokenizadores, geração
│   ├── application/       casos de uso (preparar, treinar, gerar, inspecionar, avaliar) e portas (interfaces)
│   ├── infrastructure/    arquivos, checkpoint JSON, relatório e treino paralelo com worker threads
│   ├── interface/cli/     comandos do terminal e formatação da saída
│   └── config/            presets de hiperparâmetros e caminhos
├── tests/                 51 testes (node:test), incluindo verificação numérica de gradientes
├── data/
│   ├── raw/               corpus original (.txt)
│   └── processed/         corpus normalizado e dividido em treino/validação
├── artifacts/             checkpoints, relatórios e curvas de loss
└── docs/                  arquitetura, funcionamento, dataset, experimentos e limitações
```

A organização em camadas e o papel de cada arquivo estão em [docs/ARQUITETURA.md](docs/ARQUITETURA.md).

### Arquitetura do modelo (preset default)

```text
texto ──► CharTokenizer ──► ids (até 64)
              │
              ▼
   TokenEmbedding (69 × 64) + PositionalEmbedding (64 × 64)
              │
              ▼
   ┌─ TransformerBlock ×2 ───────────────────────────────┐
   │  x = x + Dropout(Atenção causal 4 cabeças(LN(x)))  │
   │  x = x + Dropout(Linear 64→256 → ReLU → 256→64 (LN(x))) │
   └─────────────────────────────────────────────────────┘
              │
              ▼
   LayerNorm ──► Linear 64 → 69 ──► logits ──► softmax ──► próximo token
```

---

## 7. Testes e qualidade

```powershell
npm run check
```

| Suíte | O que garante |
| --- | --- |
| `tests/domain/gradients.test.ts` | A retropropagação de Linear, LayerNorm, FeedForward, atenção e do TinyGPT inteiro bate com a derivada numérica (diferenças finitas). |
| `tests/domain/model.test.ts` | Formato dos logits, máscara causal (o futuro não altera o passado), loss inicial ≈ ln(N), pesos de atenção somam 1, dropout reprodutível. |
| `tests/domain/crossEntropy.test.ts` | Loss = ln(N) com logits iguais, estabilidade numérica, gradiente softmax − one-hot. |
| `tests/domain/tokenizer.test.ts` | Ida e volta sem perdas nos dois tokenizadores, BPE determinístico e mais curto que caracteres. |
| `tests/domain/sampling.test.ts` | Temperatura 0, top-k, efeito da temperatura e sorteio reprodutível. |
| `tests/domain/optimization.test.ts` | AdamW converge, clipping limita a norma, agenda de learning rate. |
| `tests/application/training.test.ts` | O treino reduz a loss, salva o melhor checkpoint, para antecipadamente, e threads paralelas calculam os mesmos gradientes que o modo serial. |
| `tests/application/*.test.ts` | Preparação do corpus sem vazamento, checkpoint salvo e restaurado com os mesmos logits, geração reprodutível, inspeção e avaliação. |

Também estão configurados `npm run typecheck` (TypeScript 7 em modo `strict`, com `noUncheckedIndexedAccess`) e `npm run lint` (Prettier).

---

## 8. Solução de problemas

| Problema | Causa provável | Solução |
| --- | --- | --- |
| `'node' não é reconhecido...` / `command not found: node` | Node.js não instalado ou terminal aberto antes da instalação | Instale o Node.js (seção 2.2) e abra um terminal novo. |
| `a execução de scripts foi desabilitada neste sistema` (Windows) | Política de execução do PowerShell | Use `npm.cmd run ...` ou rode `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`. |
| `npm ERR! engine` ou erros estranhos de sintaxe | Node.js antigo | Atualize para o Node.js 22 LTS ou mais novo. |
| `Cannot find module 'tsx'` | Dependências não instaladas | Rode `npm install` na pasta do projeto. |
| `Checkpoint não encontrado em ...` | Ainda não existe modelo treinado nesse caminho | Rode `npm run train` (ou confira o `--checkpoint`). |
| `Corpus processado não encontrado` | Faltou preparar os dados | Rode `npm run prepare-data`. |
| `Erro de uso: --heads ...` | Combinação inválida de opções | Leia a mensagem: ela diz qual valor é aceito. `--embedding-dim` precisa ser divisível por `--heads`. |
| `[aviso] caracteres fora do vocabulário foram ignorados` | O prompt tem caracteres que não aparecem no corpus | Normal. Esses caracteres são descartados antes da geração. |
| As opções parecem ser ignoradas | Faltaram os dois traços | Use `npm run generate -- --prompt "..."` (com `--` depois do nome do comando). |
| Treino muito lento | Poucos núcleos ou preset grande | Use `npm run train:quick` ou reduza `--steps`, `--embedding-dim` e `--context`. |
| O texto gerado não faz sentido | Limitação esperada de um modelo deste tamanho | Veja [docs/LIMITACOES.md](docs/LIMITACOES.md). Temperaturas entre 0.5 e 0.8 dão textos mais legíveis. |

---

## 9. Documentação detalhada

| Documento | Conteúdo |
| --- | --- |
| [docs/COMO-FUNCIONA.md](docs/COMO-FUNCIONA.md) | O fluxo token → embedding → atenção → decode, a loss para N classes e o treino, explicados com exemplos reais |
| [docs/ARQUITETURA.md](docs/ARQUITETURA.md) | Camadas, módulos, fluxo de cada comando, treino paralelo, formato do checkpoint e decisões de projeto |
| [docs/DATASET.md](docs/DATASET.md) | Corpus incluído, pipeline de preparação e como treinar com seus próprios textos |
| [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md) | Curvas de loss, comparação entre presets e tokenizadores, e como reproduzir |
| [docs/LIMITACOES.md](docs/LIMITACOES.md) | Tamanho do modelo, contexto, overfitting, qualidade esperada e quando usar outra solução |
