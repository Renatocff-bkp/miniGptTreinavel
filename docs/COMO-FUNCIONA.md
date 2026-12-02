# Como o TinyGPT funciona: token → embedding → atenção → decode

Este documento explica o caminho que um texto percorre dentro do modelo, com exemplos reais do checkpoint incluído no projeto. Cada seção indica o arquivo onde a ideia está implementada, para quem quiser conferir o código.

Para ver tudo isso acontecer com o seu próprio texto, rode:

```powershell
npm run inspect -- --prompt "O embedding de um token"
```

## Visão geral

```mermaid
flowchart LR
    A["texto<br/>'O embed'"] -->|1. tokenizador| B["ids<br/>[20, 1, 33, 41, 30, 33, 32]"]
    B -->|2. tabela de embeddings| C["7 vetores de 64 números"]
    C -->|"+ vetor de posição"| D["7 vetores com ordem"]
    D -->|"3. 2 blocos transformer<br/>(atenção + feed forward)"| E["7 vetores com contexto"]
    E -->|"4. cabeça linear"| F["69 notas (logits)<br/>por posição"]
    F -->|"softmax + sorteio"| G["próximo token: 'd'"]
    G -->|"acrescenta e repete"| B
```

| Etapa | Entrada | Saída | Arquivo |
| --- | --- | --- | --- |
| Tokenização | texto | lista de ids inteiros | `src/domain/tokenizer/CharTokenizer.ts`, `BpeTokenizer.ts` |
| Embedding de token | ids (T) | matriz T × 64 | `src/domain/nn/TokenEmbedding.ts` |
| Embedding de posição | T | matriz T × 64 somada à anterior | `src/domain/nn/PositionalEmbedding.ts` |
| Blocos transformer (×2) | T × 64 | T × 64 | `src/domain/nn/TransformerBlock.ts` |
| Atenção causal (4 cabeças) | T × 64 | T × 64 | `src/domain/nn/CausalSelfAttention.ts` |
| Cabeça de vocabulário | T × 64 | T × 69 (logits) | `src/domain/model/TinyGPT.ts` |
| Loss | logits + alvos | um número | `src/domain/loss/CrossEntropy.ts` |
| Decode | logits da última posição | próximo token | `src/domain/generation/Sampler.ts` |

T é a quantidade de tokens do texto (no máximo 64, o tamanho da janela de contexto).

---

## 1. Tokenização: de texto para números

Uma rede neural só faz contas com números. O primeiro passo é cortar o texto em pedaços (**tokens**) e trocar cada pedaço por um número inteiro (**id**).

No modo padrão, cada caractere é um token. O vocabulário é a lista de todos os caracteres que aparecem no corpus, em ordem: `\n` é o id 0, o espaço é o id 1, e assim por diante até 68. Por isso o modelo tem **69 classes**.

```text
"O embedding" → [O=20] [·=1] [e=33] [m=41] [b=30] [e=33] [d=32] [d=32] [i=37] [n=42] [g=35]
```

(O `·` representa o espaço.)

O projeto também traz um tokenizador **BPE** (`--tokenizer bpe`). Ele começa com os caracteres e, repetidamente, junta o par de símbolos vizinhos mais frequente no corpus, criando tokens maiores como `de`, ` o`, `ção`. Com 256 tokens no vocabulário, o mesmo texto fica com metade do tamanho, o que permite ao modelo "enxergar" o dobro de texto na mesma janela. A comparação entre os dois está em [EXPERIMENTOS.md](EXPERIMENTOS.md).

## 2. Embeddings: de números para significado

Um id sozinho não diz nada. O id 33 (`e`) não é "maior" que o id 20 (`O`) em nenhum sentido útil. Então o modelo troca cada id por uma linha de uma tabela com 69 linhas e 64 colunas. Essa linha, um vetor de 64 números, é o **embedding** do token.

Uma forma de pensar: é como descrever cada token por 64 características ajustáveis. Ninguém escolhe essas características; elas começam aleatórias e o treino as ajusta para que a previsão do próximo token fique mais fácil. Tokens que aparecem em situações parecidas acabam com vetores parecidos.

O comando `inspect` mostra isso medindo a semelhança de cosseno (1 = mesma direção, 0 = sem relação) entre o vetor de um token e os demais. Saída real do checkpoint incluído:

```text
  O      [ 0.02 -0.25 -0.02  0.06 -0.14  0.17 …]  parecidos: N(0.52) o(0.49) A(0.43)
  ·      [ 0.04 -0.01 -0.07 -0.18 -0.10  0.04 …]  parecidos: â(0.48) ⏎(0.38) ú(0.19)
  e      [ 0.04  0.00 -0.04  0.01 -0.05  0.09 …]  parecidos: ê(0.29) é(0.25) a(0.24)
  i      [ 0.00 -0.10  0.20 -0.20  0.10 -0.16 …]  parecidos: ú(0.34) í(0.28) ê(0.24)
  d      [ 0.03  0.17 -0.14  0.10  0.16 -0.27 …]  parecidos: v(0.40) S(0.30) z(0.25)
```

Ninguém ensinou ao modelo que `e` se parece com `ê` e `é`, que `i` se parece com `í`, que `O` se parece com `o` e com outras maiúsculas (`N`, `A`), ou que o espaço se parece com a quebra de linha `⏎` (os dois separam palavras). Ele descobriu sozinho, porque esses caracteres aparecem em contextos parecidos. Com só 22 mil caracteres de treino, alguns vizinhos ainda são ruído (como `d` perto de `v`): mais dados deixariam esses grupos mais nítidos.

### Posição

Somar só os embeddings dos tokens perderia a ordem: "o cão mordeu o homem" e "o homem mordeu o cão" teriam a mesma soma. Por isso existe uma segunda tabela, com uma linha por posição (0 a 63). O vetor de entrada de cada posição é `embedding do token + embedding da posição`. Assim, um `e` na posição 2 e um `e` na posição 5 viram vetores diferentes.

## 3. Atenção: cada token consulta os anteriores

Depois dos embeddings, cada posição ainda só sabe "quem eu sou e onde estou". Para prever o que vem depois de `d` em "O embed", o modelo precisa saber que antes vieram `e`, `m`, `b`, `e`. A atenção é o mecanismo que traz essa informação.

### O que acontece, passo a passo

Para cada posição, três projeções lineares (multiplicações por matrizes aprendidas) criam três vetores:

| Vetor | Pergunta que responde | Analogia |
| --- | --- | --- |
| **Query** (consulta) | "O que eu estou procurando?" | O assunto que você digita numa busca |
| **Key** (chave) | "O que eu tenho a oferecer?" | O título de cada documento |
| **Value** (valor) | "Se você me escolher, o que eu entrego?" | O conteúdo do documento |

Então:

1. **Notas**: a query de uma posição é comparada com a key de cada posição anterior por produto escalar. Vetores apontando na mesma direção dão nota alta. A nota é dividida por √(tamanho da cabeça) = √16 = 4, para não ficar grande demais.
2. **Máscara causal**: notas de posições futuras são descartadas. A posição 3 só enxerga 0, 1, 2 e 3. Sem isso, durante o treino o modelo "colaria" a resposta, que está logo à frente na mesma janela. O teste `respeita a máscara causal` prova que trocar tokens futuros não altera nenhuma previsão passada.
3. **Softmax**: as notas viram pesos positivos que somam 1 (uma porcentagem de atenção).
4. **Mistura**: a saída é a média dos values, ponderada pelos pesos. Se 80% do peso vai para o token `e`, a saída é 80% "informação do `e`".

Em fórmula, por cabeça: `saída = softmax(máscara(Q·Kᵀ / √d)) · V`.

### Várias cabeças

O TinyGPT divide os 64 números em 4 cabeças de 16. Cada cabeça tem suas próprias projeções e aprende a procurar coisas diferentes: uma pode olhar para o caractere anterior, outra para o início da palavra, outra para o último espaço. As saídas das 4 cabeças são concatenadas e passam por mais uma projeção linear.

Saída real do `inspect` para o prompt "O embedding de um token", mostrando para onde o **último** token (`n`) olha em cada cabeça (c = camada, h = cabeça). Cada linha é normalizada pelo seu maior peso: o caractere mais escuro é o foco daquela cabeça.

```text
             O·embedding·de·um·token
  c1/h1                          █    foco: "k" (87.4%)
  c1/h2                  ░  ░░░░▒█░▓  foco: "k" (19.1%)
  c1/h3                       ░█ ▓    foco: "t" (36.6%)
  c1/h4                         ░ █   foco: "e" (59.5%)
  c2/h1      ░    ░  ▒ ░          █▓  foco: "e" (24.3%)
  c2/h2      ▒▒▓░░▒  ▒ ▒▒░▓▒▒░▒░▒█▒░  foco: "k" (10.1%)
  c2/h3            ░░░░░ ▒  ░█ ░ ▓    foco: "m" (18.1%)
  c2/h4            ░░  ░          ░█  foco: "n" (30.5%)
```

Dá para ler especializações diferentes:

- **c1/h1** concentra 87% do peso no `k`, dois caracteres atrás: ela "lembra" o que veio antes da sílaba atual.
- **c1/h4** olha para o `e` logo antes do `n`, ou seja, o caractere anterior.
- **c1/h3** olha para o `t` e o `k`: o começo da palavra "token".
- **c2/h2**, na segunda camada, espalha a atenção pela frase inteira, juntando um resumo de todo o contexto.

Nenhuma dessas funções foi programada: cada cabeça chegou a ela porque isso ajudava a diminuir a loss.

### O resto do bloco transformer

Cada bloco faz, nesta ordem:

```text
x = x + Atenção(LayerNorm(x))        ← mistura informação ENTRE posições
x = x + FeedForward(LayerNorm(x))    ← processa cada posição SEPARADAMENTE
```

- **Feed forward**: expande o vetor de 64 para 256 números, zera os negativos (ReLU) e comprime de volta para 64. É onde o modelo combina a informação que a atenção trouxe.
- **Conexão residual** (`x + ...`): cada parte só acrescenta uma correção ao vetor, sem substituí-lo. Isso deixa o gradiente passar direto pelas camadas durante o treino.
- **LayerNorm**: reajusta cada vetor para média 0 e variação 1 antes de cada parte, evitando números que crescem sem controle.
- **Dropout** (10%, só no treino): desliga aleatoriamente parte dos valores, o que obriga o modelo a não depender de um único caminho e reduz o overfitting.

O TinyGPT empilha 2 blocos. O segundo bloco trabalha sobre vetores que já carregam contexto, então consegue padrões mais longos.

## 4. Decode: de vetores de volta para texto

### Logits e probabilidades

Depois do último bloco e de um LayerNorm final, uma camada linear transforma o vetor de 64 números de cada posição em **69 notas**, uma por token do vocabulário. Essas notas se chamam **logits**. A softmax as transforma em probabilidades:

```text
p(token i) = e^(logit i) / soma de e^(logit j) para todos os j
```

Saída real do `inspect`: depois de "O embedding de um token", o modelo aposta assim no próximo caractere (os 5 primeiros de 69):

```text
  " "      ██████████████████████████████ 57.4%
  "s"      ██████████████                 27.3%
  ","      █████                          8.8%
  "."      ██                             3.8%
  "i"      █                              1.1%
```

O modelo acha que a palavra "token" terminou (espaço, 57%) ou que vai para o plural "tokens" (27%). As duas apostas fazem sentido em português, e a vírgula e o ponto aparecem logo atrás. Isso é o que a geração usa para escolher o próximo caractere.

### Sorteio: temperatura e top-k

Para gerar, o modelo pega as probabilidades da **última** posição e sorteia um token (`src/domain/generation/Sampler.ts`):

- **Temperatura**: os logits são divididos por ela antes da softmax. Abaixo de 1, as diferenças aumentam e o token mais provável domina (texto previsível). Acima de 1, as diferenças diminuem e tokens raros ganham chance (texto criativo, porém confuso). Com temperatura 0, o modelo escolhe sempre o mais provável.
- **Top-k**: só os k tokens mais prováveis participam do sorteio. Evita escolher um token absurdo por puro azar.

### Geração autorregressiva

O token sorteado é acrescentado ao texto e o processo inteiro se repete com o texto maior (`src/domain/generation/AutoregressiveGenerator.ts`). Se o texto passar de 64 tokens, só os 64 mais recentes entram no modelo. A geração para ao atingir `--max-tokens` ou ao encontrar a sequência de parada (por padrão, uma linha em branco, que marca fim de parágrafo).

## 5. Como o modelo aprende

### A loss: quão surpreso o modelo ficou

Prever o próximo token é um problema de classificação com **N = 69 classes**. A medida de erro adequada é a **cross-entropy** (entropia cruzada):

```text
loss = −ln( probabilidade que o modelo deu ao token correto )
```

- Se o modelo deu 100% ao token certo, a loss é −ln(1) = 0.
- Se deu 1%, a loss é −ln(0,01) ≈ 4,6.
- Em cada janela, a loss é a média das 64 posições.

**Valor de referência**: um modelo que não sabe nada dá a mesma probabilidade, 1/N, a todos os tokens. A loss dele é `−ln(1/N) = ln(N) = ln(69) ≈ 4,23`. O treino imprime esse número no início e o primeiro ponto da curva bate com ele (4,25), o que confirma que a loss está corretamente calibrada para N classes. Com BPE, N = 256 e a referência passa a ser ln(256) ≈ 5,55.

**Perplexidade** = e^loss. É mais intuitiva: perplexidade 5 significa que, em média, o modelo hesita como se tivesse 5 candidatos igualmente prováveis, contra 69 do chute cego.

A implementação (`crossEntropy`) usa o truque *log-sum-exp* para não estourar com logits grandes e devolve, junto com a loss, o gradiente `softmax − one_hot(alvo)`: subir a probabilidade do token certo e descer a dos errados.

### Retropropagação e otimização

1. **Forward**: texto → logits → loss.
2. **Backward**: cada camada implementa a derivada da sua conta e passa o gradiente para a camada anterior, do fim para o começo. O gradiente diz, para cada um dos ~113 mil pesos, para que lado ele deve mudar para a loss cair.
3. **Clipping**: se o tamanho total do gradiente passar de 1, ele é reduzido proporcionalmente (evita passos gigantes).
4. **AdamW**: atualiza cada peso com um passo adaptativo (usa média e variância recentes do gradiente) e aplica *weight decay*, que puxa os pesos levemente para zero e ajuda contra overfitting.
5. **Agenda de learning rate**: sobe linearmente nos 100 primeiros passos (warmup) e depois desce em curva de cosseno até 10% do valor máximo.

Cada passo usa um lote de 16 janelas. Os gradientes de todas as camadas são verificados em teste contra diferenças finitas (`tests/domain/gradients.test.ts`): o teste empurra um peso por 0,00001, mede quanto a loss mudou e compara com a derivada calculada pela retropropagação.

### Validação e overfitting

A cada 100 passos, o treino mede a loss num conjunto fixo de janelas de treino e de validação (texto que o modelo nunca viu). Enquanto as duas caem juntas, o modelo está aprendendo padrões gerais da língua. Quando a de treino continua caindo e a de validação para, o modelo começou a **decorar** o corpus. O checkpoint salvo é sempre o de menor loss de validação, e o treino para sozinho se ela não melhorar por 6 avaliações seguidas. A curva real está em [EXPERIMENTOS.md](EXPERIMENTOS.md).
