import { ModelCheckpoint } from "../model/ModelCheckpoint";

export interface CheckpointRepository {
  save(checkpoint: ModelCheckpoint): void;
  load(): ModelCheckpoint;
  location(): string;
}
