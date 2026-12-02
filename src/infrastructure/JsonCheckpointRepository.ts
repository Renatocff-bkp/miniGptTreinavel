import fs from "node:fs";
import path from "node:path";

import { ModelCheckpoint } from "../application/model/ModelCheckpoint";
import { CheckpointRepository } from "../application/ports/CheckpointRepository";

const STORED_DECIMALS = 1e8;

export class JsonCheckpointRepository implements CheckpointRepository {
  constructor(private readonly filePath: string) {}

  save(checkpoint: ModelCheckpoint): void {
    const compact: ModelCheckpoint = {
      ...checkpoint,
      parameters: Object.fromEntries(
        Object.entries(checkpoint.parameters).map(([name, values]) => [
          name,
          values.map((value) => Math.round(value * STORED_DECIMALS) / STORED_DECIMALS),
        ]),
      ),
    };
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
    const temporaryPath = `${this.filePath}.tmp`;
    fs.writeFileSync(temporaryPath, JSON.stringify(compact), "utf8");
    fs.renameSync(temporaryPath, this.filePath);
  }

  load(): ModelCheckpoint {
    if (!fs.existsSync(this.filePath)) {
      throw new Error(`Checkpoint não encontrado em ${this.filePath}. Rode "npm run train" primeiro.`);
    }
    return JSON.parse(fs.readFileSync(this.filePath, "utf8")) as ModelCheckpoint;
  }

  location(): string {
    return this.filePath;
  }
}
