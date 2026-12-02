import { InspectModel } from "../../../application/use-cases/InspectModel";
import { parseCommandArguments, readNumber, readString, unescapeControlCharacters } from "../arguments";
import { createContainer } from "../container";
import { bar, heading, percent, shade, visibleToken } from "../presenters/format";

const OPTIONS = {
  prompt: { type: "string", short: "p" },
  checkpoint: { type: "string" },
  top: { type: "string" },
} as const;

export function runInspect(argv: string[]): void {
  const values = parseCommandArguments(argv, OPTIONS);
  const loaded = createContainer(values.checkpoint as string | undefined).loadModel();
  const report = new InspectModel(loaded).execute({
    prompt: unescapeControlCharacters(readString(values, "prompt", "A atenção permite")),
    previewDimensions: 6,
    similarTokenCount: 3,
    topNextTokens: readNumber(values, "top", 8, { integer: true, min: 1, max: 50 }),
  });

  console.log(heading("1. Tokenização: texto → ids"));
  console.log(`Prompt: ${JSON.stringify(report.prompt)} (${report.tokens.length} tokens, janela máxima ${report.contextSize})`);
  console.log(report.tokens.map((token) => `[${visibleToken(token.text)}=${token.id}]`).join(" "));

  console.log(heading(`2. Embeddings: id → vetor de ${report.embeddingDim} números`));
  const uniqueTokens = [...new Map(report.tokens.map((token) => [token.id, token])).values()].slice(0, 8);
  for (const token of uniqueTokens) {
    const preview = token.embeddingPreview.map((value) => (value >= 0 ? " " : "") + value.toFixed(2)).join(" ");
    const neighbours = token.similarTokens.map((similar) => `${visibleToken(similar.text)}(${similar.similarity.toFixed(2)})`).join(" ");
    console.log(`  ${visibleToken(token.text).padEnd(6)} [${preview} …]  parecidos: ${neighbours}`);
  }

  console.log(heading("3. Atenção: para onde o último token olha"));
  console.log(
    "Cada linha é uma cabeça (c = camada, h = cabeça). Quanto mais escuro, mais peso o token recebe, em relação ao maior peso da linha.",
  );
  const tokenRow = report.tokens.map((token) => visibleToken(token.text).slice(-1)).join("");
  console.log(`  ${"".padEnd(10)} ${tokenRow}`);
  for (const view of report.attention) {
    const strongestWeight = Math.max(...view.weightsFromLastToken);
    const strongest = view.weightsFromLastToken.indexOf(strongestWeight);
    const label = `c${view.layer + 1}/h${view.head + 1}`;
    console.log(
      `  ${label.padEnd(10)} ${view.weightsFromLastToken.map((weight) => shade(weight / strongestWeight)).join("")}  foco: "${visibleToken(report.tokens[strongest]!.text)}" (${percent(view.weightsFromLastToken[strongest]!)})`,
    );
  }

  console.log(heading("4. Decode: probabilidades do próximo token"));
  const maxProbability = report.nextTokens[0]?.probability ?? 1;
  for (const candidate of report.nextTokens) {
    console.log(
      `  ${JSON.stringify(candidate.text).padEnd(8)} ${bar(candidate.probability, maxProbability, 30)} ${percent(candidate.probability)}`,
    );
  }
}
