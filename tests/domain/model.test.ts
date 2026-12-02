import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { crossEntropy, uniformBaselineLoss } from "../../src/domain/loss/CrossEntropy";
import { tinyModel, TINY_CONFIG } from "../support/fixtures";

describe("TinyGPT", () => {
  it("produz um logit por token do vocabulário em cada posição", () => {
    const logits = tinyModel().forward([1, 2, 3]);
    assert.deepEqual(logits.shape, [3, TINY_CONFIG.vocabSize]);
  });

  it("respeita a máscara causal: tokens futuros não alteram previsões passadas", () => {
    const model = tinyModel();
    const original = model.forward([1, 2, 3, 4, 5]);
    const changedFuture = model.forward([1, 2, 3, 9, 10]);
    for (let position = 0; position < 3; position++) {
      assert.deepEqual(Array.from(changedFuture.row(position)), Array.from(original.row(position)));
    }
    assert.notDeepEqual(Array.from(changedFuture.row(4)), Array.from(original.row(4)));
  });

  it("começa com loss próxima de ln(N) para N classes", () => {
    const model = tinyModel({ vocabSize: 40 });
    const ids = [1, 5, 9, 13, 17, 21, 25];
    const { loss } = crossEntropy(model.forward(ids), [5, 9, 13, 17, 21, 25, 29]);
    assert.ok(Math.abs(loss - uniformBaselineLoss(40)) < 0.1, `loss inicial ${loss}`);
  });

  it("expõe pesos de atenção que somam 1 e são zero no futuro", () => {
    const trace = tinyModel().forwardWithTrace([3, 1, 4, 1]);
    for (const heads of trace.attentionByLayer) {
      for (const weights of heads) {
        for (let query = 0; query < weights.rows; query++) {
          const row = Array.from(weights.row(query));
          assert.ok(Math.abs(row.reduce((a, b) => a + b, 0) - 1) < 1e-9);
          row.slice(query + 1).forEach((value) => assert.equal(value, 0));
        }
      }
    }
  });

  it("recusa sequências maiores que a janela de contexto", () => {
    assert.throws(() => tinyModel().forward(Array.from({ length: TINY_CONFIG.contextSize + 1 }, () => 1)), /janela de contexto/);
  });

  it("dropout só atua em modo de treino e é reprodutível com a mesma semente", () => {
    const model = tinyModel({ dropoutRate: 0.5 });
    const ids = [1, 2, 3, 4];
    const inference = Array.from(model.forward(ids).data);
    model.setTraining(true);
    model.reseedDropout(11);
    const first = Array.from(model.forward(ids).data);
    model.reseedDropout(11);
    const second = Array.from(model.forward(ids).data);
    model.setTraining(false);
    assert.deepEqual(first, second);
    assert.notDeepEqual(first, inference);
    assert.deepEqual(Array.from(model.forward(ids).data), inference);
  });
});
