import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { Parameter } from "../../src/domain/nn/Parameter";
import { AdamW } from "../../src/domain/optim/AdamW";
import { clipGradientNorm } from "../../src/domain/optim/gradients";
import { learningRateAt } from "../../src/domain/optim/LearningRateSchedule";
import { Tensor } from "../../src/domain/tensor/Tensor";

describe("otimização", () => {
  it("AdamW minimiza uma parábola simples", () => {
    const parameter = new Parameter("x", Tensor.fromValues([5, -3]));
    const optimizer = new AdamW({ weightDecay: 0 });
    for (let step = 0; step < 500; step++) {
      parameter.grad.data.set(parameter.value.data.map((value) => 2 * value));
      optimizer.step([parameter], 0.05);
    }
    parameter.value.data.forEach((value) => assert.ok(Math.abs(value) < 0.05, `valor final ${value}`));
  });

  it("clipping limita a norma total dos gradientes", () => {
    const parameter = new Parameter("x", Tensor.zeros([2]));
    parameter.grad.data.set([3, 4]);
    assert.equal(clipGradientNorm([parameter], 1), 5);
    assert.ok(Math.abs(Math.hypot(...parameter.grad.data) - 1) < 1e-12);
  });

  it("learning rate sobe no warmup e decai em cosseno até o mínimo", () => {
    const schedule = { peakLearningRate: 1, minLearningRate: 0.1, warmupSteps: 10, totalSteps: 110 };
    assert.equal(learningRateAt(0, schedule), 0.1);
    assert.equal(learningRateAt(9, schedule), 1);
    assert.ok(Math.abs(learningRateAt(60, schedule) - 0.55) < 1e-12);
    assert.ok(Math.abs(learningRateAt(110, schedule) - 0.1) < 1e-12);
  });
});
