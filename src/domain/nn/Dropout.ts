import { SeededRandom } from "../random/SeededRandom";
import { Tensor } from "../tensor/Tensor";
import { Layer } from "./Layer";
import { Parameter } from "./Parameter";

export class Dropout implements Layer {
  private training = false;
  private mask: Float64Array | null = null;
  private readonly random = new SeededRandom(1);

  constructor(private readonly rate: number) {
    if (rate < 0 || rate >= 1) {
      throw new Error(`A taxa de dropout precisa estar em [0, 1), recebido ${rate}.`);
    }
  }

  setTraining(training: boolean): void {
    this.training = training;
  }

  reseed(seed: number): void {
    this.random.reset(seed);
  }

  forward(input: Tensor): Tensor {
    if (!this.training || this.rate === 0) {
      this.mask = null;
      return input;
    }
    const keepScale = 1 / (1 - this.rate);
    const mask = new Float64Array(input.size);
    for (let index = 0; index < mask.length; index++) {
      mask[index] = this.random.next() < this.rate ? 0 : keepScale;
    }
    this.mask = mask;
    return input.map((value, index) => value * mask[index]!);
  }

  backward(gradOutput: Tensor): Tensor {
    const mask = this.mask;
    return mask === null ? gradOutput : gradOutput.map((grad, index) => grad * mask[index]!);
  }

  parameters(): Parameter[] {
    return [];
  }
}
