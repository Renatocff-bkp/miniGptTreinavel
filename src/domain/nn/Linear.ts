import { SeededRandom } from "../random/SeededRandom";
import { Tensor } from "../tensor/Tensor";
import { Layer, requireCache } from "./Layer";
import { Parameter } from "./Parameter";

export class Linear implements Layer {
  readonly weight: Parameter;
  readonly bias: Parameter;
  private lastInput: Tensor | null = null;

  constructor(inputSize: number, outputSize: number, random: SeededRandom, initStd = 0.02) {
    const weights = Tensor.zeros([inputSize, outputSize]).map(() => random.normal(0, initStd));
    this.weight = new Parameter("weight", weights);
    this.bias = new Parameter("bias", Tensor.zeros([outputSize]));
  }

  forward(input: Tensor): Tensor {
    this.lastInput = input;
    const output = input.matmul(this.weight.value);
    const outputSize = output.columns;
    const bias = this.bias.value.data;
    for (let index = 0; index < output.size; index++) {
      output.data[index]! += bias[index % outputSize]!;
    }
    return output;
  }

  backward(gradOutput: Tensor): Tensor {
    const input = requireCache(this.lastInput, "Linear");
    this.weight.grad.addInPlace(input.transposedMatmul(gradOutput));
    const outputSize = gradOutput.columns;
    const biasGrad = this.bias.grad.data;
    for (let index = 0; index < gradOutput.size; index++) {
      biasGrad[index % outputSize]! += gradOutput.data[index]!;
    }
    return gradOutput.matmulTransposed(this.weight.value);
  }

  parameters(): Parameter[] {
    return [this.weight, this.bias];
  }
}
