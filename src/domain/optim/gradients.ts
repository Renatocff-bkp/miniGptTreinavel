import { Parameter } from "../nn/Parameter";

export function scaleGradients(parameters: readonly Parameter[], factor: number): void {
  parameters.forEach((parameter) => parameter.grad.scaleInPlace(factor));
}

export function clipGradientNorm(parameters: readonly Parameter[], maxNorm: number): number {
  const norm = Math.sqrt(parameters.reduce((total, parameter) => total + parameter.grad.sumOfSquares(), 0));
  if (norm > maxNorm && norm > 0) {
    scaleGradients(parameters, maxNorm / norm);
  }
  return norm;
}
