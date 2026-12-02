import assert from "node:assert/strict";

import { Parameter } from "../../src/domain/nn/Parameter";
import { SeededRandom } from "../../src/domain/random/SeededRandom";
import { Tensor } from "../../src/domain/tensor/Tensor";

const EPSILON = 1e-5;

export function randomTensor(shape: number[], seed: number, scale = 1): Tensor {
  const random = new SeededRandom(seed);
  return Tensor.zeros(shape).map(() => random.normal(0, scale));
}

export function weightedSum(output: Tensor, weights: Tensor): number {
  return output.data.reduce((sum, value, index) => sum + value * weights.data[index]!, 0);
}

export function assertClose(actual: number, expected: number, label: string, tolerance = 1e-4): void {
  const scale = Math.max(1, Math.abs(actual), Math.abs(expected));
  assert.ok(Math.abs(actual - expected) / scale < tolerance, `${label}: analítico=${actual} numérico=${expected}`);
}

export function numericalDerivative(values: Float64Array, index: number, loss: () => number): number {
  const original = values[index]!;
  values[index] = original + EPSILON;
  const plus = loss();
  values[index] = original - EPSILON;
  const minus = loss();
  values[index] = original;
  return (plus - minus) / (2 * EPSILON);
}

export function checkParameterGradients(parameters: readonly Parameter[], loss: () => number, samplesPerParameter = 4): void {
  const random = new SeededRandom(99);
  for (const parameter of parameters) {
    for (let sample = 0; sample < Math.min(samplesPerParameter, parameter.size); sample++) {
      const index = random.integer(parameter.size);
      const expected = numericalDerivative(parameter.value.data, index, loss);
      assertClose(parameter.grad.data[index]!, expected, `${parameter.name}[${index}]`);
    }
  }
}
