import fs from "node:fs";
import path from "node:path";

import { SourceDocument } from "../application/data/CorpusSplitter";
import { CorpusRepository, CorpusStatistics, ProcessedCorpus } from "../application/ports/CorpusRepository";

export type CorpusPaths = {
  rawDirectory: string;
  processedDirectory: string;
};

export class FileCorpusRepository implements CorpusRepository {
  constructor(private readonly paths: CorpusPaths) {}

  readSourceDocuments(): SourceDocument[] {
    if (!fs.existsSync(this.paths.rawDirectory)) {
      throw new Error(`Pasta do corpus bruto não encontrada: ${this.paths.rawDirectory}`);
    }
    return fs
      .readdirSync(this.paths.rawDirectory)
      .filter((file) => file.toLowerCase().endsWith(".txt"))
      .sort()
      .map((file) => ({ name: file, content: fs.readFileSync(path.join(this.paths.rawDirectory, file), "utf8") }));
  }

  saveProcessed(corpus: ProcessedCorpus, statistics: CorpusStatistics): void {
    fs.mkdirSync(this.paths.processedDirectory, { recursive: true });
    fs.writeFileSync(this.trainPath(), corpus.train, "utf8");
    fs.writeFileSync(this.validationPath(), corpus.validation, "utf8");
    fs.writeFileSync(path.join(this.paths.processedDirectory, "stats.json"), JSON.stringify(statistics, null, 2) + "\n", "utf8");
  }

  readProcessed(): ProcessedCorpus {
    if (!fs.existsSync(this.trainPath()) || !fs.existsSync(this.validationPath())) {
      throw new Error(`Corpus processado não encontrado em ${this.paths.processedDirectory}. Rode "npm run prepare-data" primeiro.`);
    }
    return {
      train: fs.readFileSync(this.trainPath(), "utf8"),
      validation: fs.readFileSync(this.validationPath(), "utf8"),
    };
  }

  private trainPath(): string {
    return path.join(this.paths.processedDirectory, "train.txt");
  }

  private validationPath(): string {
    return path.join(this.paths.processedDirectory, "validation.txt");
  }
}
