export const HELP_TEXT = `TinyGPT - mini GPT treinável em TypeScript puro

Uso: npm run cli -- <comando> [opções]   (ou os atalhos npm run prepare-data | train | generate | chat | inspect | evaluate)

Comandos
  prepare    Normaliza data/raw/*.txt e cria data/processed/{train,validation}.txt
               --validation-every <n>   1 parágrafo a cada n vai para validação (padrão 10)

  train      Treina o modelo e salva o melhor checkpoint em artifacts/tinygpt.json
               --preset <quick|default|large>   conjunto de hiperparâmetros (padrão default)
               --steps <n>  --batch-size <n>  --learning-rate <x>
               --context <n>  --embedding-dim <n>  --heads <n>  --layers <n>  --dropout <x>
               --tokenizer <char|bpe>  --bpe-vocab <n>
               --eval-interval <n>  --patience <n>  --seed <n>  --checkpoint <arquivo>
               --workers <n>   threads que calculam gradientes em paralelo (padrão: núcleos - 1, máx. 8)

  generate   Gera a continuação de um texto
               --prompt, -p <texto>      início do texto (use \\n para quebra de linha)
               --max-tokens <n>          limite de tokens novos (padrão 240)
               --temperature, -t <x>     0 = determinístico, 0.8 = padrão, >1 = mais criativo
               --top-k <n>               sorteia só entre os n tokens mais prováveis (0 = todos)
               --seed <n>                semente do sorteio (mesma semente = mesmo texto)
               --stop <texto>            para ao gerar este texto (padrão "\\n\\n"; "" desativa)
               --interactive, -i         modo conversa no terminal
               --stats                   mostra quantidade de tokens e confiança média

  inspect    Mostra o fluxo token → embedding → atenção → decode para um prompt
               --prompt, -p <texto>  --top <n>

  evaluate   Calcula loss, perplexidade e acerto em treino/validação contra baselines

  help       Mostra esta ajuda

Exemplos
  npm run prepare-data
  npm run train -- --preset quick
  npm run generate -- --prompt "Era uma vez" --temperature 0.6
  npm run inspect -- --prompt "O embedding"
`;

export function runHelp(): void {
  console.log(HELP_TEXT);
}
