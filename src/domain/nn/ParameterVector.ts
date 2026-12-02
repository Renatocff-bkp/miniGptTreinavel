import { Parameter } from "./Parameter";

export function totalSize(parameters: readonly Parameter[]): number {
  return parameters.reduce((total, parameter) => total + parameter.size, 0);
}

export function flattenValues(parameters: readonly Parameter[]): Float64Array {
  return flatten(parameters, (parameter) => parameter.value.data);
}

export function flattenGradients(parameters: readonly Parameter[]): Float64Array {
  return flatten(parameters, (parameter) => parameter.grad.data);
}

export function loadValues(parameters: readonly Parameter[], vector: Float64Array): void {
  let offset = 0;
  for (const parameter of parameters) {
    parameter.value.data.set(vector.subarray(offset, offset + parameter.size));
    offset += parameter.size;
  }
}

export function addGradients(parameters: readonly Parameter[], vector: Float64Array): void {
  let offset = 0;
  for (const parameter of parameters) {
    const grad = parameter.grad.data;
    for (let index = 0; index < grad.length; index++) grad[index]! += vector[offset + index]!;
    offset += parameter.size;
  }
}

function flatten(parameters: readonly Parameter[], select: (parameter: Parameter) => Float64Array): Float64Array {
  const vector = new Float64Array(totalSize(parameters));
  let offset = 0;
  for (const parameter of parameters) {
    vector.set(select(parameter), offset);
    offset += parameter.size;
  }
  return vector;
}
