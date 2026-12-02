# Dataset de treino

## 1. O corpus incluído

O corpus fica em `data/raw/` e foi escrito para este projeto (texto original, em português, sem dados pessoais). São cinco documentos com estilos diferentes, de propósito, para que dê para observar o que o modelo aprende de cada um:

| Arquivo | Estilo | O que o modelo pode aprender |
| --- | --- | --- |
| `01-como-funciona-um-modelo-de-linguagem.txt` | Explicação didática | Vocabulário técnico: token, embedding, atenção, loss |
| `02-manual-do-colaborador.txt` | Manual interno de uma empresa fictícia (Vila Lumen) | Linguagem de política interna: prazos, regras, benefícios |
| `03-boas-praticas-de-engenharia.txt` | Texto técnico de engenharia | Frases sobre código, testes e arquitetura |
| `04-contos-curtos.txt` | Contos que começam com "Era uma vez" | Estrutura narrativa repetitiva |
| `05-perguntas-frequentes.txt` | Pares "Pergunta: / Resposta:" | Formato fixo de diálogo |

Números depois de `npm run prepare-data` (também gravados em `data/processed/stats.json`):

| Medida | Valor |
| --- | --- |
| Documentos | 5 |
| Parágrafos de treino / validação | 96 / 10 |
| Caracteres de treino / validação | 21.703 / 2.200 |
| Caracteres distintos (vocabulário do tokenizador de caracteres) | 69 |

> **Escala**: 22 mil caracteres equivalem a umas 10 páginas de livro. Modelos comerciais são treinados com trilhões de tokens. Esse tamanho foi escolhido para o treino rodar em minutos num notebook. As consequências estão em [LIMITACOES.md](LIMITACOES.md).

## 2. Pipeline de preparação

`npm run prepare-data` executa o caso de uso `PrepareCorpus`:

1. **Leitura**: todos os arquivos `.txt` de `data/raw/`, em ordem alfabética (resultado igual em qualquer máquina).
2. **Normalização** (`src/application/data/TextNormalizer.ts`):
   - Unicode NFC (um "ã" vira sempre o mesmo caractere, venha de onde vier);
   - `\r\n` → `\n`;
   - aspas curvas → aspas retas, travessões → hífen, reticências `…` → `...`;
   - espaços duplicados e espaços nas pontas das linhas são removidos;
   - três ou mais quebras de linha viram duas (separador de parágrafo).
   Isso reduz o vocabulário sem perder conteúdo: menos classes para o modelo distinguir.
3. **Divisão treino/validação** (`CorpusSplitter.ts`): cada documento é quebrado em parágrafos (linha em branco). O 10º, 20º, 30º... parágrafo de cada documento vai para validação, o resto para treino.
   - Como a divisão é por parágrafo inteiro, nenhum trecho da validação aparece no treino.
   - Como a regra vale para cada documento, todos os estilos aparecem nos dois conjuntos.
   - A divisão é determinística: sem sorteio, mesmo resultado sempre.
4. **Saída** em `data/processed/`: `train.txt`, `validation.txt` e `stats.json`.

Para mudar a proporção, use `npm run prepare-data -- --validation-every 5` (1 a cada 5 parágrafos, ou seja, 20% para validação).

## 3. Do texto às janelas de treino

O treino não usa o texto inteiro de uma vez. A cada passo, ele sorteia **janelas** de `contextSize` tokens (64 no preset padrão):

```text
texto:   "A atenção permite que cada token..."
entrada:  A · a t e n ç ã o · p e r m i t e
alvo:     · a t e n ç ã o · p e r m i t e ·
```

O alvo é a entrada deslocada uma posição. Uma janela de 64 tokens gera 64 exercícios de "qual é o próximo token?" ao mesmo tempo, um por posição, graças à máscara causal (cada posição só enxerga o que veio antes dela).

Para medir a evolução, o treino usa um conjunto fixo de janelas de treino e de validação (sorteadas uma vez com semente), de modo que as curvas de loss sejam comparáveis entre avaliações. O comando `npm run evaluate` vai além e percorre **todo** o texto em janelas consecutivas.

## 4. Como treinar com o seu próprio texto

1. Coloque um ou mais arquivos `.txt` (UTF-8) em `data/raw/`. Pode apagar os exemplos.
   - Separe parágrafos com uma linha em branco.
   - Use pelo menos uns 10 parágrafos por arquivo para que todos contribuam com a validação.
   - Quanto mais texto, melhor: a partir de 100 mil caracteres a qualidade melhora bastante.
2. Rode:
   ```powershell
   npm run prepare-data
   npm run train
   ```
3. Gere texto com um começo que faça sentido no seu corpus:
   ```powershell
   npm run generate -- --prompt "Primeiras palavras"
   ```

O tokenizador é recriado a partir do novo texto, então qualquer idioma ou alfabeto funciona. Caracteres que nunca aparecem no corpus não existem no vocabulário; se aparecerem no prompt, o comando `generate` avisa e os ignora.

> **Privacidade**: o checkpoint guarda pesos que podem reproduzir trechos do corpus de treino (veja a seção de overfitting em [LIMITACOES.md](LIMITACOES.md)). Não compartilhe `artifacts/` treinados com documentos confidenciais.
