import readline from "node:readline/promises";

import { GenerateText, GenerationResult, GenerationSettings } from "../../../application/use-cases/GenerateText";
import { GENERATION_DEFAULTS } from "../../../config/presets";
import { parseCommandArguments, readNumber, readString, unescapeControlCharacters } from "../arguments";
import { createContainer } from "../container";
import { percent } from "../presenters/format";

const OPTIONS = {
  prompt: { type: "string", short: "p" },
  "max-tokens": { type: "string" },
  temperature: { type: "string", short: "t" },
  "top-k": { type: "string" },
  seed: { type: "string" },
  stop: { type: "string" },
  checkpoint: { type: "string" },
  interactive: { type: "boolean", short: "i" },
  stats: { type: "boolean" },
} as const;

export async function runGenerate(argv: string[]): Promise<void> {
  const values = parseCommandArguments(argv, OPTIONS);
  const generator = new GenerateText(createContainer(values.checkpoint as string | undefined).loadModel());
  const base: Omit<GenerationSettings, "prompt"> = {
    maxNewTokens: readNumber(values, "max-tokens", GENERATION_DEFAULTS.maxNewTokens, { integer: true, min: 1, max: 5000 }),
    temperature: readNumber(values, "temperature", GENERATION_DEFAULTS.temperature, { min: 0, max: 5 }),
    topK: readNumber(values, "top-k", GENERATION_DEFAULTS.topK, { integer: true, min: 0 }),
    seed: readNumber(values, "seed", GENERATION_DEFAULTS.seed, { integer: true, min: 0 }),
    stopSequence: unescapeControlCharacters(readString(values, "stop", GENERATION_DEFAULTS.stopSequence)),
  };
  const showStats = values.stats === true;

  if (values.interactive === true) {
    await interactiveSession(generator, base, showStats);
    return;
  }

  const prompt = unescapeControlCharacters(readString(values, "prompt", "A atenção permite"));
  printResult(generateStreaming(generator, { ...base, prompt }), showStats);
}

function generateStreaming(generator: GenerateText, settings: GenerationSettings): GenerationResult {
  const prompt = settings.prompt;
  process.stdout.write(process.stdout.isTTY ? `\x1b[1m${prompt}\x1b[0m` : prompt);
  return generator.execute(settings, (text) => process.stdout.write(text));
}

function printResult(result: GenerationResult, showStats: boolean): void {
  process.stdout.write("\n");
  if (result.removedCharacters.length > 0) {
    console.log(
      `\n[aviso] caracteres fora do vocabulário foram ignorados: ${result.removedCharacters.map((character) => JSON.stringify(character)).join(" ")}`,
    );
  }
  if (showStats) {
    console.log(`\n[estatísticas] ${result.tokens.length} tokens gerados, confiança média ${percent(result.averageProbability)}`);
  }
}

async function interactiveSession(generator: GenerateText, base: Omit<GenerationSettings, "prompt">, showStats: boolean): Promise<void> {
  const terminal = readline.createInterface({ input: process.stdin, output: process.stdout });
  console.log('Modo interativo: digite o início de um texto e pressione Enter. Digite "sair" para encerrar.\n');
  let round = 0;
  try {
    while (true) {
      const prompt = (await terminal.question("> ")).trim();
      if (prompt === "") continue;
      if (["sair", "exit", "quit"].includes(prompt.toLowerCase())) break;
      printResult(generateStreaming(generator, { ...base, prompt, seed: base.seed + round++ }), showStats);
      console.log("");
    }
  } finally {
    terminal.close();
  }
}
