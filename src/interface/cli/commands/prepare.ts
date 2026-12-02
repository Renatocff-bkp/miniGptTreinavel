import { PrepareCorpus } from "../../../application/use-cases/PrepareCorpus";
import { PREPARE_DEFAULTS } from "../../../config/presets";
import { parseCommandArguments, readNumber } from "../arguments";
import { createContainer } from "../container";
import { heading } from "../presenters/format";

export function runPrepare(argv: string[]): void {
  const values = parseCommandArguments(argv, { "validation-every": { type: "string" } });
  const validationEvery = readNumber(values, "validation-every", PREPARE_DEFAULTS.validationEvery, { integer: true, min: 2 });
  const { corpus, paths } = createContainer();
  const statistics = new PrepareCorpus(corpus).execute(validationEvery);

  console.log(heading("Corpus preparado"));
  console.log(`Documentos lidos ....... ${statistics.documents.length} (${statistics.documents.join(", ")})`);
  console.log(
    `Parágrafos treino/val .. ${statistics.trainParagraphs} / ${statistics.validationParagraphs} (1 a cada ${validationEvery} vai para validação)`,
  );
  console.log(
    `Caracteres treino/val .. ${statistics.trainCharacters.toLocaleString("pt-BR")} / ${statistics.validationCharacters.toLocaleString("pt-BR")}`,
  );
  console.log(`Caracteres distintos ... ${statistics.distinctCharacters}`);
  console.log(`Saída .................. ${paths.processedCorpus}`);
  console.log("\nPróximo passo: npm run train");
}
