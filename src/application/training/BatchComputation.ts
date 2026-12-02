import { crossEntropy } from "../../domain/loss/CrossEntropy";
import { TinyGPT } from "../../domain/model/TinyGPT";
import { TrainingWindow } from "../data/Windows";

export type SeededWindow = TrainingWindow & { dropoutSeed: number };

export type LossSum = {
  lossSum: number;
  tokenCount: number;
};

export function accumulateGradients(model: TinyGPT, windows: readonly SeededWindow[], batchSize: number): number {
  model.setTraining(true);
  let lossSum = 0;
  for (const window of windows) {
    model.reseedDropout(window.dropoutSeed);
    const { loss, gradLogits } = crossEntropy(model.forward(window.input), window.target);
    model.backward(gradLogits.scaleInPlace(1 / batchSize));
    lossSum += loss;
  }
  return lossSum;
}

export function sumLoss(model: TinyGPT, windows: readonly TrainingWindow[]): LossSum {
  model.setTraining(false);
  let lossSum = 0;
  let tokenCount = 0;
  for (const window of windows) {
    lossSum += crossEntropy(model.forward(window.input), window.target).loss * window.target.length;
    tokenCount += window.target.length;
  }
  return { lossSum, tokenCount };
}
