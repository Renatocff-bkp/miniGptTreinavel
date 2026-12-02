import { SourceDocument } from "../../src/application/data/CorpusSplitter";
import { ModelCheckpoint } from "../../src/application/model/ModelCheckpoint";
import { CheckpointRepository } from "../../src/application/ports/CheckpointRepository";
import { CorpusRepository, CorpusStatistics, ProcessedCorpus } from "../../src/application/ports/CorpusRepository";
import { TrainingObserver } from "../../src/application/ports/TrainingObserver";

export class InMemoryCorpusRepository implements CorpusRepository {
  statistics: CorpusStatistics | null = null;

  constructor(
    private processed: ProcessedCorpus,
    private readonly documents: SourceDocument[] = [],
  ) {}

  readSourceDocuments(): SourceDocument[] {
    return this.documents;
  }

  saveProcessed(corpus: ProcessedCorpus, statistics: CorpusStatistics): void {
    this.processed = corpus;
    this.statistics = statistics;
  }

  readProcessed(): ProcessedCorpus {
    return this.processed;
  }
}

export class InMemoryCheckpointRepository implements CheckpointRepository {
  saved: ModelCheckpoint | null = null;
  saveCount = 0;

  save(checkpoint: ModelCheckpoint): void {
    this.saved = structuredClone(checkpoint);
    this.saveCount++;
  }

  load(): ModelCheckpoint {
    if (!this.saved) throw new Error("nenhum checkpoint salvo");
    return this.saved;
  }

  location(): string {
    return "memória";
  }
}

export const silentObserver: TrainingObserver = {
  onStart: () => {},
  onEvaluation: () => {},
  onEarlyStop: () => {},
};
