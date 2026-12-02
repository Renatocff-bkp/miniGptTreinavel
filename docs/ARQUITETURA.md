# Arquitetura do projeto

Este documento descreve como o código está organizado e por quê. Para entender o que acontece dentro do modelo (tokens, embeddings, atenção), leia [COMO-FUNCIONA.md](COMO-FUNCIONA.md).

## 1. Visão geral em camadas

O código segue uma arquitetura em camadas (no estilo *Clean Architecture*). A regra é uma só: **uma camada só pode importar camadas mais internas**. O domínio não sabe que existem arquivos, terminal ou threads.

```mermaid
flowchart TB
    subgraph interface["interface/cli  (entrada e saída no terminal)"]
        main["main.ts → commands/*"]
        presenters["presenters (tabelas, barras, heatmap)"]
    end
    subgraph infrastructure["infrastructure  (detalhes técnicos)"]
        files["FileCorpusRepository / JsonCheckpointRepository"]
        report["TrainingReportWriter"]
        workers["parallel/WorkerBatchEngine + batchWorker"]
    end
    subgraph application["application  (casos de uso)"]
        usecases["PrepareCorpus · TrainModel · GenerateText · InspectModel · EvaluateModel"]
        ports["ports (interfaces): CorpusRepository, CheckpointRepository, BatchEngine, TrainingObserver"]
    end
    subgraph domain["domain  (matemática pura, sem I/O)"]
        tensor["Tensor"] --> nn["nn: Linear, LayerNorm, ReLU, Dropout, Embeddings, Atenção, Bloco"]
        nn --> model["TinyGPT"]
        loss["CrossEntropy"]
        optim["AdamW, clipping, agenda de LR"]
        tok["Tokenizers: Char e BPE"]
        gen["Sampler + gerador autorregressivo"]
    end
    interface --> application
    interface --> infrastructure
    infrastructure --> application
    application --> domain
    infrastructure --> domain
```

| Camada | Pasta | Responsabilidade | Exemplos |
| --- | --- | --- | --- |
| Domínio | `src/domain` | Regras matemáticas do modelo. Não lê arquivos, não escreve no terminal, não conhece threads. | `Tensor`, `CausalSelfAttention`, `TinyGPT`, `crossEntropy`, `AdamW`, `CharTokenizer`, `BpeTokenizer` |
| Aplicação | `src/application` | Orquestra o domínio para cumprir um objetivo do usuário. Define **portas** (interfaces) para o que precisa do mundo externo. | `TrainModel`, `GenerateText`, `EvaluateModel`, `InspectModel`, `PrepareCorpus` |
| Infraestrutura | `src/infrastructure` | Implementa as portas com tecnologia concreta: sistema de arquivos, JSON, Markdown, `worker_threads`. | `FileCorpusRepository`, `JsonCheckpointRepository`, `WorkerBatchEngine` |
| Interface | `src/interface/cli` | Lê argumentos, monta as dependências (composition root) e apresenta resultados. | `main.ts`, `commands/train.ts`, `ConsoleTrainingObserver` |
| Configuração | `src/config` | Presets de hiperparâmetros e caminhos padrão, num único lugar. | `presets.ts`, `paths.ts` |

### Por que isso importa na prática

- **Testabilidade**: os testes do treino usam repositórios em memória (`tests/support/inMemory.ts`) no lugar de arquivos, sem mudar uma linha do caso de uso.
- **Troca de tecnologia**: a porta `BatchEngine` tem duas implementações, `SerialBatchEngine` (uma thread) e `WorkerBatchEngine` (várias threads). O `TrainModel` não sabe qual está usando.
- **Auditabilidade**: toda a matemática do modelo está em `src/domain`, em arquivos pequenos e sem dependências externas.

## 2. Mapa dos módulos

```text
src/
├── domain/
│   ├── tensor/Tensor.ts                 matriz de Float64 com matmul, transposta e fatias de colunas
│   ├── random/SeededRandom.ts           gerador pseudoaleatório com semente (reprodutibilidade)
│   ├── tokenizer/
│   │   ├── Tokenizer.ts                 contrato comum e snapshot serializável
│   │   ├── CharTokenizer.ts             1 caractere = 1 token
│   │   ├── BpeTokenizer.ts              Byte Pair Encoding treinado no corpus
│   │   └── TokenizerFactory.ts          cria/restaura o tokenizador escolhido
│   ├── nn/
│   │   ├── Parameter.ts                 peso + gradiente com nome
│   │   ├── Layer.ts                     contrato forward/backward/parameters
│   │   ├── Linear.ts                    y = xW + b
│   │   ├── Relu.ts                      não linearidade
│   │   ├── LayerNorm.ts                 normalização por posição
│   │   ├── Dropout.ts                   regularização com semente controlável
│   │   ├── TokenEmbedding.ts            tabela id → vetor
│   │   ├── PositionalEmbedding.ts       tabela posição → vetor
│   │   ├── CausalSoftmax.ts             softmax com máscara causal e sua derivada
│   │   ├── CausalSelfAttention.ts       atenção multi-cabeça (Q, K, V, saída)
│   │   ├── FeedForward.ts               Linear → ReLU → Linear
│   │   ├── TransformerBlock.ts          pre-LayerNorm + residual + atenção + feed forward
│   │   └── ParameterVector.ts           achata/restaura pesos (usado pelas threads)
│   ├── model/
│   │   ├── ModelConfig.ts               hiperparâmetros da arquitetura + validação
│   │   └── TinyGPT.ts                   embeddings → N blocos → LayerNorm → cabeça de vocabulário
│   ├── loss/CrossEntropy.ts             cross-entropy multiclasse estável e seu gradiente
│   ├── optim/                           AdamW, clipping de gradiente, warmup + cosseno
│   └── generation/                      softmax com temperatura, top-k e loop autorregressivo
├── application/
│   ├── data/                            normalização, divisão treino/validação, janelas de treino
│   ├── model/ModelCheckpoint.ts         formato do checkpoint e reconstrução do modelo
│   ├── ports/                           interfaces para repositórios, motor de lotes e observador
│   ├── training/                        cálculo de gradiente por lote, motor serial, early stopping, estimativa de loss
│   └── use-cases/                       PrepareCorpus, TrainModel, GenerateText, InspectModel, EvaluateModel, LoadModel
├── infrastructure/
│   ├── FileCorpusRepository.ts          lê data/raw e grava data/processed
│   ├── JsonCheckpointRepository.ts      grava o checkpoint de forma atômica (arquivo temporário + rename)
│   ├── TrainingReportWriter.ts          relatório Markdown + histórico CSV
│   └── parallel/                        worker threads que calculam gradientes em paralelo
├── interface/cli/                       comandos, parsing de argumentos e apresentação
└── config/                              presets (quick, default, large) e caminhos
```

## 3. Fluxo de cada comando

### `npm run prepare-data`

```mermaid
sequenceDiagram
    participant CLI as commands/prepare
    participant UC as PrepareCorpus
    participant Repo as FileCorpusRepository
    CLI->>UC: execute(validationEvery)
    UC->>Repo: readSourceDocuments()  (data/raw/*.txt)
    UC->>UC: normalizeText() + splitCorpus()
    UC->>Repo: saveProcessed()  (train.txt, validation.txt, stats.json)
    UC-->>CLI: estatísticas
```

A divisão é feita **por parágrafo inteiro**: 1 a cada 10 parágrafos de cada documento vai para validação. Assim o texto de validação nunca aparece no treino, nem parcialmente.

### `npm run train`

```mermaid
sequenceDiagram
    participant CLI as commands/train
    participant UC as TrainModel
    participant Engine as BatchEngine (serial ou workers)
    participant Model as TinyGPT
    participant Ckpt as CheckpointRepository
    CLI->>UC: execute(settings)
    UC->>UC: treina o tokenizador e codifica treino/validação
    loop cada passo
        UC->>Engine: computeGradients(lote de janelas)
        Engine->>Model: forward → cross-entropy → backward (por janela)
        UC->>Model: clipping + AdamW com learning rate da agenda
        alt passo de avaliação
            UC->>Engine: measureLoss(janelas fixas de treino e validação)
            UC->>Ckpt: salva se a validação melhorou
            UC->>UC: EarlyStopping decide se para
        end
    end
    UC-->>CLI: TrainingResult
    CLI->>CLI: gera amostras e escreve relatório
```

### `npm run generate`, `inspect` e `evaluate`

Os três carregam o checkpoint com `LoadModel` e executam um caso de uso somente leitura:

- `GenerateText`: limpa caracteres desconhecidos do prompt, chama o gerador autorregressivo e transmite cada token para o terminal assim que ele é sorteado.
- `InspectModel`: roda um forward com rastreamento (`forwardWithTrace`) e devolve tokens, vetores de embedding, vizinhos mais parecidos, pesos de atenção de cada cabeça e as probabilidades do próximo token.
- `EvaluateModel`: percorre todo o texto de treino e de validação em janelas consecutivas e calcula loss, perplexidade, bits por token, acerto top-1 e duas referências (chute uniforme e frequência de tokens).

## 4. Treino paralelo com worker threads

JavaScript executa cada script em uma única thread. Para usar todos os núcleos do processador, o `WorkerBatchEngine`:

1. Cria N workers (padrão: núcleos − 1, no máximo 8). Cada worker constrói sua própria cópia do `TinyGPT`.
2. A cada passo, envia para todos os workers o vetor atual de pesos e uma fatia do lote.
3. Cada worker executa forward e backward nas suas janelas e devolve o vetor de gradientes.
4. A thread principal soma os gradientes, aplica clipping e AdamW.

Cada janela carrega sua própria semente de dropout (`dropoutSeed`). Por isso o resultado é o mesmo com 1 ou com 8 threads; o teste `workers paralelos calculam os mesmos gradientes que o modo serial` garante isso com tolerância de 1e-12.

## 5. Formato do checkpoint

`artifacts/tinygpt.json` é um JSON legível com quatro partes:

```json
{
  "formatVersion": 1,
  "model": { "vocabSize": 69, "contextSize": 64, "embeddingDim": 64, "headCount": 4, "layerCount": 2, "hiddenMultiplier": 4, "dropoutRate": 0.1, "seed": 42 },
  "tokenizer": { "kind": "char", "alphabet": ["\n", " ", "!", "..."] },
  "training": { "trainedAt": "...", "step": 1900, "trainLoss": 1.33, "validationLoss": 1.68, "settings": { } },
  "parameters": { "tokenEmbedding.table": [ ... ], "blocks.0.attention.query.weight": [ ... ], "...": [ ] }
}
```

- O tokenizador é salvo junto com os pesos. Um vocabulário diferente do usado no treino tornaria os ids sem sentido, por isso `restoreFromCheckpoint` confere se o tamanho bate.
- Cada parâmetro tem um nome hierárquico (`blocks.1.feedForward.expand.weight`), o que permite auditar qualquer peso.
- A gravação é atômica: o arquivo é escrito como `.tmp` e renomeado, então uma interrupção no meio do treino não corrompe o checkpoint anterior.

## 6. Decisões de projeto

| Decisão | Motivo |
| --- | --- |
| TypeScript puro, sem bibliotecas de ML | Cada conta fica visível e auditável, que é o objetivo do protótipo. |
| Pre-LayerNorm (normaliza antes da atenção e do feed forward) | Treino mais estável em redes pequenas, padrão em GPT-2 e posteriores. |
| Embeddings de posição aprendidos | Simples de explicar e de inspecionar; mesma escolha do GPT-2. |
| Inicialização normal(0; 0,02) e projeções residuais escaladas por 1/√(2·camadas) | Evita que a soma das conexões residuais cresça com a profundidade. |
| AdamW + warmup + cosseno + clipping | Combinação padrão para Transformers; reduz instabilidade no início e refina no fim. |
| Early stopping pela loss de validação | Combate overfitting num corpus pequeno e garante que o checkpoint salvo é o que melhor generaliza. |
| Tokenizador de caracteres como padrão, BPE opcional | Caracteres nunca geram token desconhecido e deixam a atenção fácil de visualizar; BPE mostra como modelos reais encurtam sequências. |
| `Float64Array` e laços explícitos | Precisão suficiente para verificar gradientes numericamente e desempenho aceitável no V8. |
| Testes com `node:test` | Sem dependência extra; roda com `npm test`. |
