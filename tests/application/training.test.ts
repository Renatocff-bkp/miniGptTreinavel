import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { randomWindows } from "../../src/application/data/Windows";
import { SerialBatchEngine } from "../../src/application/training/SerialBatchEngine";
import { TrainingSettings, TrainModel } from "../../src/application/use-cases/TrainModel";
import { flattenGradients } from "../../src/domain/nn/ParameterVector";
import { SeededRandom } from "../../src/domain/random/SeededRandom";
import { WorkerBatchEngine } from "../../src/infrastructure/parallel/WorkerBatchEngine";
import { SAMPLE_CORPUS, tinyModel } from "../support/fixtures";
import { InMemoryCheckpointRepository, InMemoryCorpusRepository, silentObserver } from "../support/inMemory";

const SETTINGS: TrainingSettings = {
  architecture: { contextSize: 16, embeddingDim: 16, headCount: 2, layerCount: 1, hiddenMultiplier: 2, dropoutRate: 0, seed: 1 },
  tokenizer: { kind: "char", bpeVocabSize: 64 },
  optimization: { steps: 120, batchSize: 8, learningRate: 1e-2, minLearningRate: 1e-3, warmupSteps: 10, weightDecay: 0, gradientClip: 1 },
  evaluation: { interval: 40, windows: 8, patience: 10 },
};

describe("treino", () => {
  it("reduz a loss bem abaixo de ln(N) e salva o melhor checkpoint", async () => {
    const checkpoints = new InMemoryCheckpointRepository();
    const result = await new TrainModel(
      new InMemoryCorpusRepository(SAMPLE_CORPUS),
      checkpoints,
      silentObserver,
      (model) => new SerialBatchEngine(model),
    ).execute(SETTINGS);

    assert.ok(result.history[0]!.trainLoss > result.baselineLoss - 0.2);
    assert.ok(result.bestValidationLoss < result.baselineLoss * 0.75, `melhor validação ${result.bestValidationLoss}`);
    assert.equal(checkpoints.load().training.step, result.bestStep);
    assert.equal(checkpoints.load().model.vocabSize, result.vocabSize);
  });

  it("para antecipadamente quando a validação deixa de melhorar", async () => {
    const result = await new TrainModel(
      new InMemoryCorpusRepository(SAMPLE_CORPUS),
      new InMemoryCheckpointRepository(),
      silentObserver,
      (model) => new SerialBatchEngine(model),
    ).execute({
      ...SETTINGS,
      optimization: { ...SETTINGS.optimization, steps: 2000, learningRate: 3e-2 },
      evaluation: { interval: 20, windows: 4, patience: 2 },
    });

    assert.equal(result.stoppedEarly, true);
    assert.ok(result.stepsRun < 2000);
  });

  it("workers paralelos calculam os mesmos gradientes que o modo serial", async () => {
    const model = tinyModel({ dropoutRate: 0.2 });
    const random = new SeededRandom(4);
    const ids = Array.from({ length: 60 }, (_, index) => (index * 7) % model.config.vocabSize);
    const batch = randomWindows(ids, model.config.contextSize, 6, random).map((window, index) => ({ ...window, dropoutSeed: index }));

    const serial = new SerialBatchEngine(model);
    const serialLoss = await serial.computeGradients(batch);
    const serialGradients = flattenGradients(model.parameters());

    const parallel = new WorkerBatchEngine(model, 3);
    try {
      const parallelLoss = await parallel.computeGradients(batch);
      const parallelGradients = flattenGradients(model.parameters());
      assert.ok(Math.abs(parallelLoss - serialLoss) < 1e-12);
      parallelGradients.forEach((value, index) => assert.ok(Math.abs(value - serialGradients[index]!) < 1e-12));
      assert.ok(Math.abs((await parallel.measureLoss(batch)) - (await serial.measureLoss(batch))) < 1e-12);
    } finally {
      await parallel.close();
    }
  });
});
