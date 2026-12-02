import { Parameter } from "../nn/Parameter";

export type AdamWOptions = {
  beta1?: number;
  beta2?: number;
  epsilon?: number;
  weightDecay?: number;
};

type Moments = { first: Float64Array; second: Float64Array };

export class AdamW {
  private readonly moments = new Map<string, Moments>();
  private readonly beta1: number;
  private readonly beta2: number;
  private readonly epsilon: number;
  private readonly weightDecay: number;
  private stepCount = 0;

  constructor(options: AdamWOptions = {}) {
    this.beta1 = options.beta1 ?? 0.9;
    this.beta2 = options.beta2 ?? 0.95;
    this.epsilon = options.epsilon ?? 1e-8;
    this.weightDecay = options.weightDecay ?? 0.01;
  }

  get steps(): number {
    return this.stepCount;
  }

  step(parameters: readonly Parameter[], learningRate: number): void {
    this.stepCount++;
    const firstCorrection = 1 - this.beta1 ** this.stepCount;
    const secondCorrection = 1 - this.beta2 ** this.stepCount;

    for (const parameter of parameters) {
      const { first, second } = this.momentsFor(parameter);
      const values = parameter.value.data;
      const grads = parameter.grad.data;
      const decay = parameter.appliesWeightDecay ? this.weightDecay : 0;

      for (let index = 0; index < values.length; index++) {
        const grad = grads[index]!;
        first[index] = this.beta1 * first[index]! + (1 - this.beta1) * grad;
        second[index] = this.beta2 * second[index]! + (1 - this.beta2) * grad * grad;
        const update = first[index]! / firstCorrection / (Math.sqrt(second[index]! / secondCorrection) + this.epsilon);
        values[index] = values[index]! - learningRate * (update + decay * values[index]!);
      }
    }
  }

  private momentsFor(parameter: Parameter): Moments {
    let moments = this.moments.get(parameter.name);
    if (!moments) {
      moments = { first: new Float64Array(parameter.size), second: new Float64Array(parameter.size) };
      this.moments.set(parameter.name, moments);
    }
    return moments;
  }
}
