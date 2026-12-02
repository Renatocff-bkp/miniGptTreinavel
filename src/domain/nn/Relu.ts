import { Tensor } from "../tensor/Tensor";
import { Layer, requireCache } from "./Layer";
import { Parameter } from "./Parameter";

export class Relu implements Layer {
  private lastInput: Tensor | null = null;

  forward(input: Tensor): Tensor {
    this.lastInput = input;
    return input.map((value) => (value > 0 ? value : 0));
  }

  backward(gradOutput: Tensor): Tensor {
    const input = requireCache(this.lastInput, "Relu");
    return gradOutput.map((grad, index) => (input.data[index]! > 0 ? grad : 0));
  }

  parameters(): Parameter[] {
    return [];
  }
}
