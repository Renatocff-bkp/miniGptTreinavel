import { splitCorpus } from "../data/CorpusSplitter";
import { normalizeText } from "../data/TextNormalizer";
import { CorpusRepository, CorpusStatistics } from "../ports/CorpusRepository";

export class PrepareCorpus {
  constructor(private readonly corpus: CorpusRepository) {}

  execute(validationEvery: number): CorpusStatistics {
    const documents = this.corpus
      .readSourceDocuments()
      .map((document) => ({ name: document.name, content: normalizeText(document.content) }))
      .filter((document) => document.content.length > 0);

    if (documents.length === 0) {
      throw new Error("Nenhum documento encontrado. Adicione arquivos .txt em data/raw.");
    }

    const split = splitCorpus(documents, validationEvery);
    const statistics: CorpusStatistics = {
      documents: documents.map((document) => document.name),
      trainParagraphs: split.trainParagraphs,
      validationParagraphs: split.validationParagraphs,
      trainCharacters: split.train.length,
      validationCharacters: split.validation.length,
      distinctCharacters: new Set(Array.from(split.train + split.validation)).size,
      validationEvery,
    };

    this.corpus.saveProcessed({ train: split.train, validation: split.validation }, statistics);
    return statistics;
  }
}
