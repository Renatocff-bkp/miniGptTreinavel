import { TinyGPT } from "../../domain/model/TinyGPT";
import { TrainingWindow } from "../data/Windows";
import { SeededWindow } from "../training/BatchComputation";

export interface BatchEngine {
  readonly workerCount: number;
  computeGradients(batch: readonly SeededWindow[]): Promise<number>;
  measureLoss(windows: readonly TrainingWindow[]): Promise<number>;
  close(): Promise<void>;
}

export type BatchEngineFactory = (model: TinyGPT) => BatchEngine;
