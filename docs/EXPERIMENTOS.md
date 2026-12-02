# Experimentos e resultados

Todos os números abaixo foram obtidos com o código e o corpus deste repositório, semente 42, em um computador com 16 núcleos lógicos (8 threads de treino). Como tudo usa sementes fixas, rodar os mesmos comandos reproduz os mesmos valores (o tempo varia com a máquina).

## 1. Modelo principal (`artifacts/tinygpt.json`)

```powershell
npm run prepare-data
npm run train
npm run evaluate
```

### Configuração

| Item | Valor |
| --- | --- |
| Tokenizador | caracteres, N = 69 classes |
| Arquitetura | contexto 64, embedding 64, 4 cabeças, 2 blocos, feed forward 4× (256), dropout 0,1 |
| Parâmetros | 113.093 |
| Otimização | AdamW (β = 0,9 / 0,95, weight decay 0,05), lr máx. 3e-3 → mín. 3e-4 (warmup 100 + cosseno), lote 16, clipping 1,0 |
| Avaliação | a cada 100 passos, 48 janelas fixas de treino e 48 de validação, paciência 6 |

### Curva de loss

{{CHAR_CURVE}}

### Avaliação completa (`npm run evaluate`)

{{CHAR_EVAL}}

**Como ler**

- O ponto inicial bate com ln(69) = 4,23: a loss está calibrada para N classes e o modelo começa sem saber nada.
- Só saber a frequência de cada caractere já derruba a loss para 3,02. O que o modelo ganha a mais (de 3,02 para 1,73) vem do **contexto**, ou seja, da atenção.
- Perplexidade 5,6 na validação: em média o modelo hesita entre ~6 caracteres, contra 69 no chute cego.
- Acerto top-1 de 49%: o caractere mais provável segundo o modelo é o correto em metade das posições de texto nunca visto.

## 2. Comparações

| Experimento | Comando | Parâmetros | Melhor passo | Loss validação (janelas fixas) | bits/caractere validação | Tempo |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{{COMPARISON}}

> A loss por token não é comparável entre tokenizadores, porque um token BPE cobre ~2 caracteres. A coluna **bits por caractere** (calculada por `npm run evaluate`) normaliza isso: é o custo médio, em bits, para prever cada caractere do texto de validação.

### 2.1. Preset quick

{{QUICK_TEXT}}

### 2.2. Tokenizador BPE

{{BPE_TEXT}}

### 2.3. Sem dropout

{{NODROP_TEXT}}

## 3. Conclusões

{{CONCLUSIONS}}

## 4. Como reproduzir cada linha da tabela

```powershell
npm run prepare-data
npm run train
npm run train -- --preset quick --checkpoint artifacts/quick.json
npm run train -- --tokenizer bpe --checkpoint artifacts/tinygpt-bpe.json
npm run train -- --dropout 0 --patience 100 --checkpoint artifacts/sem-dropout.json
npm run evaluate -- --checkpoint artifacts/tinygpt-bpe.json
```

Cada treino grava ao lado do checkpoint um relatório (`*-report.md`) e a curva completa em CSV (`*-history.csv`).
