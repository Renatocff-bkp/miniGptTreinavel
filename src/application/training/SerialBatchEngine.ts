import { TinyGPT } from "../../domain/model/TinyGPT";
import { TrainingWindow } from "../data/Windows";
import { BatchEngine } from "../ports/BatchEngine";
import { accumulateGradients, SeededWindow, sumLoss } from "./BatchComputation";

export class SerialBatchEngine implements BatchEngine {
  readonly workerCount = 1;

  constructor(private readonly model: TinyGPT) {}

  async computeGradients(batch: readonly SeededWindow[]): Promise<number> {
    this.model.zeroGrad();
    return accumulateGradients(this.model, batch, batch.length) / batch.length;
  }

  async measureLoss(windows: readonly TrainingWindow[]): Promise<number> {
    const { lossSum, tokenCount } = sumLoss(this.model, windows);
    return lossSum / Math.max(1, tokenCount);
  }

  async close(): Promise<void> {}
}
