import { describe, it } from "node:test";

import { crossEntropy } from "../../src/domain/loss/CrossEntropy";
import { CausalSelfAttention } from "../../src/domain/nn/CausalSelfAttention";
import { FeedForward } from "../../src/domain/nn/FeedForward";
import { Layer } from "../../src/domain/nn/Layer";
import { LayerNorm } from "../../src/domain/nn/LayerNorm";
import { Linear } from "../../src/domain/nn/Linear";
import { SeededRandom } from "../../src/domain/random/SeededRandom";
import { tinyModel } from "../support/fixtures";
import { assertClose, checkParameterGradients, numericalDerivative, randomTensor, weightedSum } from "../support/gradientCheck";

function checkLayer(layer: Layer, inputShape: number[]): void {
  const input = randomTensor(inputShape, 1);
  const projection = randomTensor(layer.forward(input).shape as number[], 2);
  const loss = () => weightedSum(layer.forward(input), projection);

  layer.parameters().forEach((parameter) => parameter.zeroGrad());
  layer.forward(input);
  const gradInput = layer.backward(projection);

  checkParameterGradients(layer.parameters(), loss);
  for (let index = 0; index < input.size; index += 3) {
    assertClose(gradInput.data[index]!, numericalDerivative(input.data, index, loss), `entrada[${index}]`);
  }
}

describe("verificação numérica dos gradientes (retropropagação vs. diferenças finitas)", () => {
  it("Linear", () => checkLayer(new Linear(5, 4, new SeededRandom(3), 0.5), [3, 5]));
  it("LayerNorm", () => checkLayer(new LayerNorm(6), [4, 6]));
  it("FeedForward (Linear → ReLU → Linear)", () => checkLayer(new FeedForward(6, 2, new SeededRandom(4), 0.5), [4, 6]));
  it("atenção causal com várias cabeças", () => checkLayer(new CausalSelfAttention(8, 2, new SeededRandom(5), 0.5), [5, 8]));

  it("TinyGPT completo com cross-entropy", () => {
    const model = tinyModel();
    const ids = [1, 4, 2, 8, 5, 7];
    const targets = [4, 2, 8, 5, 7, 3];
    const loss = () => crossEntropy(model.forward(ids), targets).loss;

    model.zeroGrad();
    model.backward(crossEntropy(model.forward(ids), targets).gradLogits);
    checkParameterGradients(model.parameters(), loss, 3);
  });
});
