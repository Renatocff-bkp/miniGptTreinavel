import { Tensor } from "../tensor/Tensor";

export type LossResult = {
  loss: number;
  gradLogits: Tensor;
};

export function crossEntropy(logits: Tensor, targets: readonly number[]): LossResult {
  const { rows: length, columns: vocabSize } = logits;
  if (targets.length !== length) {
    throw new Error(`Esperados ${length} alvos, recebidos ${targets.length}.`);
  }

  const gradLogits = Tensor.zeros([length, vocabSize]);
  let totalLoss = 0;

  for (let position = 0; position < length; position++) {
    const target = targets[position]!;
    if (!Number.isInteger(target) || target < 0 || target >= vocabSize) {
      throw new Error(`O alvo ${target} está fora do vocabulário (0..${vocabSize - 1}).`);
    }
    const row = logits.row(position);
    const logSumExp = logSumExpOf(row);
    totalLoss += logSumExp - row[target]!;

    const gradRow = gradLogits.row(position);
    for (let classIndex = 0; classIndex < vocabSize; classIndex++) {
      gradRow[classIndex] = Math.exp(row[classIndex]! - logSumExp) / length;
    }
    gradRow[target]! -= 1 / length;
  }

  return { loss: totalLoss / length, gradLogits };
}

export function uniformBaselineLoss(vocabSize: number): number {
  return Math.log(vocabSize);
}

export function softmax(values: ArrayLike<number>): number[] {
  const logSumExp = logSumExpOf(values);
  return Array.from(values, (value) => Math.exp(value - logSumExp));
}

function logSumExpOf(values: ArrayLike<number>): number {
  let max = -Infinity;
  for (let index = 0; index < values.length; index++) max = Math.max(max, values[index]!);
  let sum = 0;
  for (let index = 0; index < values.length; index++) sum += Math.exp(values[index]! - max);
  return max + Math.log(sum);
}
