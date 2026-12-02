import { EvaluateModel, SplitEvaluation } from "../../../application/use-cases/EvaluateModel";
import { parseCommandArguments } from "../arguments";
import { createContainer } from "../container";
import { heading, percent } from "../presenters/format";

export function runEvaluate(argv: string[]): void {
  const values = parseCommandArguments(argv, { checkpoint: { type: "string" } });
  const container = createContainer(values.checkpoint as string | undefined);
  const loaded = container.loadModel();
  const report = new EvaluateModel(loaded).execute(container.corpus.readProcessed());
  const training = loaded.checkpoint.training;

  console.log(heading("Avaliação do checkpoint"));
  console.log(`Arquivo ................ ${container.paths.checkpoint}`);
  console.log(`Treinado em ............ ${training.trainedAt} (passo ${training.step})`);
  console.log(`Vocabulário (N classes)  ${report.vocabSize}`);
  console.log("");
  console.log("  conjunto  |  loss  | perplexidade | bits/token | bits/caractere | acerto top-1 | tokens");
  printRow("treino", report.train);
  printRow("validação", report.validation);
  console.log(heading("Referências para comparar"));
  console.log(`Chute uniforme ln(N) ... ${report.uniformBaseline.toFixed(4)}  (modelo que não aprendeu nada)`);
  console.log(`Frequência de tokens ... ${report.unigramBaseline.toFixed(4)}  (só sabe quais tokens são comuns, ignora contexto)`);
  console.log(`Modelo (validação) ..... ${report.validation.loss.toFixed(4)}  (usa o contexto via atenção)`);
  console.log(`Gap treino→validação ... ${report.generalizationGap.toFixed(4)}  ${interpretGap(report.generalizationGap)}`);
  console.log("\nbits/caractere permite comparar modelos com tokenizadores diferentes (char × BPE): quanto menor, melhor.");
}

function printRow(name: string, split: SplitEvaluation): void {
  console.log(
    `  ${name.padEnd(9)} | ${split.loss.toFixed(4)} | ${split.perplexity.toFixed(2).padStart(12)} | ${split.bitsPerToken.toFixed(3).padStart(10)} | ${split.bitsPerCharacter.toFixed(3).padStart(14)} | ${percent(split.accuracy).padStart(12)} | ${split.tokens.toLocaleString("pt-BR")}`,
  );
}

function interpretGap(gap: number): string {
  if (gap < 0.15) return "(baixo: o modelo generaliza bem para texto novo do mesmo estilo)";
  if (gap < 0.5) return "(moderado: começa a decorar o treino)";
  return "(alto: overfitting, o modelo decorou o corpus de treino)";
}
