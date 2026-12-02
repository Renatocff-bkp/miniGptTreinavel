import { Tensor } from "../tensor/Tensor";

export class Parameter {
  constructor(
    readonly name: string,
    readonly value: Tensor,
    readonly grad: Tensor = Tensor.zeros(value.shape),
  ) {}

  get appliesWeightDecay(): boolean {
    return this.value.rank === 2;
  }

  get size(): number {
    return this.value.size;
  }

  zeroGrad(): void {
    this.grad.fill(0);
  }

  withPrefix(prefix: string): Parameter {
    return new Parameter(`${prefix}.${this.name}`, this.value, this.grad);
  }
}

export function prefixParameters(prefix: string, parameters: readonly Parameter[]): Parameter[] {
  return parameters.map((parameter) => parameter.withPrefix(prefix));
}
