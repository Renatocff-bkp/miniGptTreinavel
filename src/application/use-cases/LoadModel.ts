import { LoadedModel, restoreFromCheckpoint } from "../model/ModelCheckpoint";
import { CheckpointRepository } from "../ports/CheckpointRepository";

export class LoadModel {
  constructor(private readonly checkpoints: CheckpointRepository) {}

  execute(): LoadedModel {
    return restoreFromCheckpoint(this.checkpoints.load());
  }
}
