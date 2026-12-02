import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { EarlyStopping } from "../../src/application/training/EarlyStopping";

describe("parada antecipada", () => {
  it("guarda o melhor ponto e para após N avaliações sem melhora", () => {
    const stopping = new EarlyStopping(2);
    assert.equal(stopping.record({ step: 0, trainLoss: 4, validationLoss: 4 }), true);
    assert.equal(stopping.record({ step: 100, trainLoss: 2, validationLoss: 2.5 }), true);
    assert.equal(stopping.record({ step: 200, trainLoss: 1.5, validationLoss: 2.6 }), false);
    assert.equal(stopping.shouldStop, false);
    assert.equal(stopping.record({ step: 300, trainLoss: 1.2, validationLoss: 2.7 }), false);
    assert.equal(stopping.shouldStop, true);
    assert.deepEqual(stopping.best, { step: 100, trainLoss: 2, validationLoss: 2.5 });
  });
});
