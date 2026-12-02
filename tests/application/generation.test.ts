import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { createCheckpoint, LoadedModel, restoreFromCheckpoint } from "../../src/application/model/ModelCheckpoint";
import { EvaluateModel } from "../../src/application/use-cases/EvaluateModel";
import { GenerateText } from "../../src/application/use-cases/GenerateText";
import { InspectModel } from "../../src/application/use-cases/InspectModel";
import { CharTokenizer } from "../../src/domain/tokenizer/CharTokenizer";
import { SAMPLE_CORPUS, tinyModel } from "../support/fixtures";

function loadedModel(): LoadedModel {
  const tokenizer = CharTokenizer.train(SAMPLE_CORPUS.train + SAMPLE_CORPUS.validation);
  const model = tinyModel({ vocabSize: tokenizer.vocabSize, contextSize: 12 });
  return restoreFromCheckpoint(
    createCheckpoint(model, tokenizer, {
      trainedAt: "",
      step: 0,
      trainLoss: 0,
      validationLoss: 0,
      trainTokens: 0,
      validationTokens: 0,
      settings: {},
    }),
  );
}

describe("geração, inspeção e avaliação", () => {
  const loaded = loadedModel();
  const settings = { prompt: "o gato", maxNewTokens: 30, temperature: 0.9, topK: 5, seed: 3 };

  it("gera o mesmo texto para a mesma semente e respeita o limite de tokens", () => {
    const first = new GenerateText(loaded).execute(settings);
    const second = new GenerateText(loaded).execute(settings);
    assert.equal(first.completion, second.completion);
    assert.equal(first.tokens.length, 30);
  });

  it("transmite cada pedaço gerado para a interface", () => {
    const streamed: string[] = [];
    const result = new GenerateText(loaded).execute(settings, (text) => streamed.push(text));
    assert.equal(streamed.join(""), result.completion);
  });

  it("ignora caracteres fora do vocabulário e informa quais foram", () => {
    const result = new GenerateText(loaded).execute({ ...settings, prompt: "o GATO!" });
    assert.deepEqual(result.removedCharacters, ["G", "A", "T", "O", "!"]);
    assert.equal(result.prompt, "o ");
  });

  it("para ao encontrar a sequência de parada, sem incluí-la no texto", () => {
    const result = new GenerateText(loaded).execute({ ...settings, temperature: 1.5, topK: 0, maxNewTokens: 400, stopSequence: "o" });
    assert.ok(result.tokens.length < 400);
    assert.equal(result.completion.includes("o"), false);
  });

  it("inspeciona tokens, embeddings, atenção e próximos tokens", () => {
    const report = new InspectModel(loaded).execute({ prompt: "o gato", previewDimensions: 4, similarTokenCount: 2, topNextTokens: 3 });
    assert.equal(report.tokens.length, 6);
    assert.equal(report.attention.length, 4);
    report.attention.forEach((view) => assert.equal(view.weightsFromLastToken.length, 6));
    assert.equal(report.nextTokens.length, 3);
  });

  it("avalia com perplexidade e baselines comparáveis", () => {
    const report = new EvaluateModel(loaded).execute(SAMPLE_CORPUS);
    assert.ok(Math.abs(report.uniformBaseline - Math.log(report.vocabSize)) < 1e-12);
    assert.ok(Math.abs(report.validation.perplexity - Math.exp(report.validation.loss)) < 1e-9);
    assert.ok(report.unigramBaseline < report.uniformBaseline);
  });
});
