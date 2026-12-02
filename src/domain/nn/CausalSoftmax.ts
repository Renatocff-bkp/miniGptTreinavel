import { Tensor } from "../tensor/Tensor";

export function causalSoftmax(scores: Tensor): Tensor {
  const size = scores.rows;
  const weights = Tensor.zeros([size, size]);
  for (let query = 0; query < size; query++) {
    let max = -Infinity;
    for (let key = 0; key <= query; key++) max = Math.max(max, scores.get(query, key));
    let sum = 0;
    for (let key = 0; key <= query; key++) {
      const exponential = Math.exp(scores.get(query, key) - max);
      weights.set(query, key, exponential);
      sum += exponential;
    }
    for (let key = 0; key <= query; key++) weights.set(query, key, weights.get(query, key) / sum);
  }
  return weights;
}

export function softmaxBackward(weights: Tensor, gradWeights: Tensor): Tensor {
  const { rows, columns } = weights;
  const gradScores = Tensor.zeros([rows, columns]);
  for (let r = 0; r < rows; r++) {
    let dot = 0;
    for (let c = 0; c < columns; c++) dot += gradWeights.get(r, c) * weights.get(r, c);
    for (let c = 0; c < columns; c++) {
      gradScores.set(r, c, weights.get(r, c) * (gradWeights.get(r, c) - dot));
    }
  }
  return gradScores;
}
