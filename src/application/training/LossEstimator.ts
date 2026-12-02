import { crossEntropy } from "../../domain/loss/CrossEntropy";
import { argmax } from "../../domain/generation/Sampler";
import { TinyGPT } from "../../domain/model/TinyGPT";
import { TrainingWindow } from "../data/Windows";

export type LossEstimate = {
  loss: number;
  accuracy: number;
  tokens: number;
};

export function estimateLoss(model: TinyGPT, windows: readonly TrainingWindow[]): LossEstimate {
  model.setTraining(false);
  let weightedLoss = 0;
  let correct = 0;
  let tokens = 0;

  for (const window of windows) {
    const logits = model.forward(window.input);
    weightedLoss += crossEntropy(logits, window.target).loss * window.target.length;
    window.target.forEach((target, position) => {
      if (argmax(logits.row(position)) === target) correct++;
    });
    tokens += window.target.length;
  }

  return {
    loss: tokens === 0 ? Number.NaN : weightedLoss / tokens,
    accuracy: tokens === 0 ? 0 : correct / tokens,
    tokens,
  };
}
