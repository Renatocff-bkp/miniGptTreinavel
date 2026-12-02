import { UsageError } from "./arguments";
import { runEvaluate } from "./commands/evaluate";
import { runGenerate } from "./commands/generate";
import { HELP_TEXT, runHelp } from "./commands/help";
import { runInspect } from "./commands/inspect";
import { runPrepare } from "./commands/prepare";
import { runTrain } from "./commands/train";

const COMMANDS: Record<string, (argv: string[]) => void | Promise<void>> = {
  prepare: runPrepare,
  train: runTrain,
  generate: runGenerate,
  inspect: runInspect,
  evaluate: runEvaluate,
  help: runHelp,
};

async function main(): Promise<void> {
  const [commandName = "help", ...argv] = process.argv.slice(2);
  const command = COMMANDS[commandName];
  if (!command) {
    throw new UsageError(`Comando desconhecido "${commandName}".`);
  }
  await command(argv);
}

main().catch((error: unknown) => {
  if (error instanceof UsageError) {
    console.error(`Erro de uso: ${error.message}\n\n${HELP_TEXT}`);
  } else {
    console.error(`Erro: ${error instanceof Error ? error.message : String(error)}`);
  }
  process.exitCode = 1;
});
