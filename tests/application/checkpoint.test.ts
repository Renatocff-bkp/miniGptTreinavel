import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";

import { createCheckpoint, restoreFromCheckpoint } from "../../src/application/model/ModelCheckpoint";
import { CharTokenizer } from "../../src/domain/tokenizer/CharTokenizer";
import { JsonCheckpointRepository } from "../../src/infrastructure/JsonCheckpointRepository";
import { tinyModel } from "../support/fixtures";

const METADATA = {
  trainedAt: "2026-01-01T00:00:00.000Z",
  step: 1,
  trainLoss: 1,
  validationLoss: 1,
  trainTokens: 1,
  validationTokens: 1,
  settings: {},
};

describe("checkpoint", () => {
  const tokenizer = CharTokenizer.train("abcdefghijk");
  const model = tinyModel({ vocabSize: tokenizer.vocabSize, seed: 3 });

  it("salva e restaura configuração, vocabulário e pesos em JSON", () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "tinygpt-"));
    const repository = new JsonCheckpointRepository(path.join(directory, "modelo.json"));
    repository.save(createCheckpoint(model, tokenizer, METADATA));

    const restored = restoreFromCheckpoint(repository.load());
    const ids = tokenizer.encode("abcab");
    const expected = model.forward(ids);
    const actual = restored.model.forward(ids);
    actual.data.forEach((value, index) => assert.ok(Math.abs(value - expected.data[index]!) < 1e-6));
    assert.equal(restored.tokenizer.decode(ids), "abcab");
    fs.rmSync(directory, { recursive: true, force: true });
  });

  it("detecta checkpoints incompletos", () => {
    const checkpoint = createCheckpoint(model, tokenizer, METADATA);
    delete checkpoint.parameters["finalNorm.gain"];
    assert.throws(() => restoreFromCheckpoint(checkpoint), /finalNorm.gain/);
  });

  it("orienta a treinar quando o arquivo não existe", () => {
    assert.throws(() => new JsonCheckpointRepository(path.join(os.tmpdir(), "nao-existe.json")).load(), /npm run train/);
  });
});
