import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { crossEntropy } from "../../src/domain/loss/CrossEntropy";
import { Tensor } from "../../src/domain/tensor/Tensor";

describe("cross-entropy multiclasse", () => {
  it("vale ln(N) quando todas as N classes têm o mesmo logit", () => {
    const { loss } = crossEntropy(Tensor.zeros([3, 50]), [0, 10, 49]);
    assert.ok(Math.abs(loss - Math.log(50)) < 1e-12);
  });

  it("se aproxima de zero quando o alvo domina", () => {
    const logits = Tensor.fromRows([[20, 0, 0]]);
    assert.ok(crossEntropy(logits, [0]).loss < 1e-8);
  });

  it("tem gradiente softmax − one-hot, com soma zero por linha", () => {
    const logits = Tensor.fromRows([
      [1, 2, 3],
      [0.5, -1, 2],
    ]);
    const { gradLogits } = crossEntropy(logits, [2, 0]);
    for (let row = 0; row < 2; row++) {
      const sum = Array.from(gradLogits.row(row)).reduce((a, b) => a + b, 0);
      assert.ok(Math.abs(sum) < 1e-12);
    }
    assert.ok(gradLogits.get(0, 2) < 0 && gradLogits.get(1, 0) < 0);
  });

  it("é numericamente estável com logits enormes", () => {
    const { loss } = crossEntropy(Tensor.fromRows([[1000, 999, -1000]]), [1]);
    assert.ok(Number.isFinite(loss));
  });

  it("valida o alvo", () => {
    assert.throws(() => crossEntropy(Tensor.zeros([1, 3]), [3]), /fora do vocabulário/);
    assert.throws(() => crossEntropy(Tensor.zeros([2, 3]), [1]), /Esperados 2 alvos/);
  });
});
