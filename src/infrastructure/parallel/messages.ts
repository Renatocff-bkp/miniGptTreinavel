import { TrainingWindow } from "../../application/data/Windows";
import { SeededWindow } from "../../application/training/BatchComputation";
import { ModelConfig } from "../../domain/model/ModelConfig";

export type WorkerInit = {
  config: ModelConfig;
};

export type WorkerRequest =
  | { kind: "gradients"; parameters: Float64Array; windows: SeededWindow[]; batchSize: number }
  | { kind: "loss"; parameters: Float64Array; windows: TrainingWindow[] };

export type WorkerResponse = {
  lossSum: number;
  tokenCount: number;
  gradients: Float64Array | null;
};
