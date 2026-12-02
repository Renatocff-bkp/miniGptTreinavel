import { SourceDocument } from "../data/CorpusSplitter";

export type ProcessedCorpus = {
  train: string;
  validation: string;
};

export type CorpusStatistics = {
  documents: string[];
  trainParagraphs: number;
  validationParagraphs: number;
  trainCharacters: number;
  validationCharacters: number;
  distinctCharacters: number;
  validationEvery: number;
};

export interface CorpusRepository {
  readSourceDocuments(): SourceDocument[];
  saveProcessed(corpus: ProcessedCorpus, statistics: CorpusStatistics): void;
  readProcessed(): ProcessedCorpus;
}
