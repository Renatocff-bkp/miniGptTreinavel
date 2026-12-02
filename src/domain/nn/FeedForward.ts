import { SeededRandom } from "../random/SeededRandom";
import { Tensor } from "../tensor/Tensor";
import { Relu } from "./Relu";
import { Layer } from "./Layer";
import { Linear } from "./Linear";
import { Parameter, prefixParameters } from "./Parameter";

export class FeedForward implements Layer {
  private readonly expand: Linear;
  private readonly activation = new Relu();
  private readonly contract: Linear;

  constructor(dimension: number, hiddenMultiplier: number, random: SeededRandom, outputInitStd: number) {
    const hiddenSize = dimension * hiddenMultiplier;
    this.expand = new Linear(dimension, hiddenSize, random);
    this.contract = new Linear(hiddenSize, dimension, random, outputInitStd);
  }

  forward(input: Tensor): Tensor {
    return this.contract.forward(this.activation.forward(this.expand.forward(input)));
  }

  backward(gradOutput: Tensor): Tensor {
    return this.expand.backward(this.activation.backward(this.contract.backward(gradOutput)));
  }

  parameters(): Parameter[] {
    return [...prefixParameters("expand", this.expand.parameters()), ...prefixParameters("contract", this.contract.parameters())];
  }
}
