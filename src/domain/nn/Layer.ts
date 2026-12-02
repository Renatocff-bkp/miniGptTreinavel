import { Tensor } from "../tensor/Tensor";
import { Parameter } from "./Parameter";

export interface Layer {
  forward(input: Tensor): Tensor;
  backward(gradOutput: Tensor): Tensor;
  parameters(): Parameter[];
}

export function requireCache<T>(value: T | null, layerName: string): T {
  if (value === null) {
    throw new Error(`${layerName}.backward() chamado antes de forward().`);
  }
  return value;
}
