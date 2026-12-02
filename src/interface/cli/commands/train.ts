import os from "node:os";

import { SerialBatchEngine } from "../../../application/training/SerialBatchEngine";
import { GenerateText } from "../../../application/use-cases/GenerateText";
import { TrainingSettings, TrainModel } from "../../../application/use-cases/TrainModel";
import { isPresetName, REPORT_SAMPLE_PROMPTS, TRAINING_PRESETS } from "../../../config/presets";
import { TinyGPT } from "../../../domain/model/TinyGPT";
import { isTokenizerKind } from "../../../domain/tokenizer/TokenizerFactory";
import { WorkerBatchEngine } from "../../../infrastructure/parallel/WorkerBatchEngine";
import { parseCommandArguments, readNumber, readString, UsageError } from "../arguments";
import { createContainer } from "../container";
import { ConsoleTrainingObserver } from "../presenters/ConsoleTrainingObserver";
import { duration, heading } from "../presenters/format";

const OPTIONS = {
  preset: { type: "string" },
  steps: { type: "string" },
  "batch-size": { type: "string" },
  "learning-rate": { type: "string" },
  context: { type: "string" },
  "embedding-dim": { type: "string" },
  heads: { type: "string" },
  layers: { type: "string" },
  dropout: { type: "string" },
  tokenizer: { type: "string" },
  "bpe-vocab": { type: "string" },
  "eval-interval": { type: "string" },
  patience: { type: "string" },
  seed: { type: "string" },
  checkpoint: { type: "string" },
  workers: { type: "string" },
} as const;

const DEFAULT_WORKERS = Math.max(1, Math.min(8, os.availableParallelism() - 1));

export async function runTrain(argv: string[]): Promise<void> {
  const values = parseCommandArguments(argv, OPTIONS);
  const settings = buildSettings(values);
  const workers = Math.min(
    readNumber(values, "workers", DEFAULT_WORKERS, { integer: true, min: 1, max: 64 }),
    settings.optimization.batchSize,
  );
  const container = createContainer(values.checkpoint as string | undefined);
  const engineFactory =
    workers > 1 ? (model: TinyGPT) => new WorkerBatchEngine(model, workers) : (model: TinyGPT) => new SerialBatchEngine(model);

  const result = await new TrainModel(container.corpus, container.checkpoints, new ConsoleTrainingObserver(), engineFactory).execute(
    settings,
  );
  const generator = new GenerateText(container.loadModel());
  const samples = REPORT_SAMPLE_PROMPTS.map((prompt) => {
    const generated = generator.execute({
      prompt,
      maxNewTokens: 160,
      temperature: 0.7,
      topK: 10,
      seed: settings.architecture.seed,
      stopSequence: "\n\n",
    });
    return { prompt: generated.prompt, completion: generated.completion };
  });
  const { markdownPath, historyPath } = container.reports.write({ settings, result, samples });

  console.log(heading("Treino concluído"));
  console.log(
    `Melhor validação ....... ${result.bestValidationLoss.toFixed(4)} no passo ${result.bestStep} (baseline ln(N) = ${result.baselineLoss.toFixed(4)})`,
  );
  console.log(
    `Perplexidade ........... ${Math.exp(result.bestValidationLoss).toFixed(2)} (o modelo hesita entre ~${Math.exp(result.bestValidationLoss).toFixed(1)} tokens em média)`,
  );
  console.log(`Duração ................ ${duration(result.durationMs)} (min:seg) com ${result.workerCount} thread(s)`);
  console.log(`Checkpoint ............. ${result.checkpointPath}`);
  console.log(`Relatório .............. ${markdownPath}`);
  console.log(`Histórico (CSV) ........ ${historyPath}`);
  console.log(heading("Amostra"));
  console.log(samples[0]!.prompt + samples[0]!.completion);
  console.log('\nPróximo passo: npm run generate -- --prompt "A atenção permite"');
}

function buildSettings(values: Record<string, string | boolean | undefined>): TrainingSettings {
  const presetName = readString(values, "preset", "default");
  if (!isPresetName(presetName)) {
    throw new UsageError(`--preset deve ser quick, default ou large (recebido "${presetName}").`);
  }
  const preset = TRAINING_PRESETS[presetName];
  const tokenizerKind = readString(values, "tokenizer", preset.tokenizer.kind);
  if (!isTokenizerKind(tokenizerKind)) {
    throw new UsageError(`--tokenizer deve ser char ou bpe (recebido "${tokenizerKind}").`);
  }

  const settings: TrainingSettings = {
    architecture: {
      contextSize: readNumber(values, "context", preset.architecture.contextSize, { integer: true, min: 2, max: 512 }),
      embeddingDim: readNumber(values, "embedding-dim", preset.architecture.embeddingDim, { integer: true, min: 4, max: 512 }),
      headCount: readNumber(values, "heads", preset.architecture.headCount, { integer: true, min: 1, max: 16 }),
      layerCount: readNumber(values, "layers", preset.architecture.layerCount, { integer: true, min: 1, max: 12 }),
      hiddenMultiplier: preset.architecture.hiddenMultiplier,
      dropoutRate: readNumber(values, "dropout", preset.architecture.dropoutRate, { min: 0, max: 0.9 }),
      seed: readNumber(values, "seed", preset.architecture.seed, { integer: true, min: 0 }),
    },
    tokenizer: {
      kind: tokenizerKind,
      bpeVocabSize: readNumber(values, "bpe-vocab", preset.tokenizer.bpeVocabSize, { integer: true, min: 32, max: 4096 }),
    },
    optimization: {
      ...preset.optimization,
      steps: readNumber(values, "steps", preset.optimization.steps, { integer: true, min: 1 }),
      batchSize: readNumber(values, "batch-size", preset.optimization.batchSize, { integer: true, min: 1, max: 512 }),
      learningRate: readNumber(values, "learning-rate", preset.optimization.learningRate, { min: 1e-6, max: 1 }),
    },
    evaluation: {
      ...preset.evaluation,
      interval: readNumber(values, "eval-interval", preset.evaluation.interval, { integer: true, min: 1 }),
      patience: readNumber(values, "patience", preset.evaluation.patience, { integer: true, min: 1 }),
    },
  };

  if (settings.architecture.embeddingDim % settings.architecture.headCount !== 0) {
    throw new UsageError(
      `--embedding-dim (${settings.architecture.embeddingDim}) precisa ser divisível por --heads (${settings.architecture.headCount}).`,
    );
  }
  settings.optimization.minLearningRate = Math.min(settings.optimization.minLearningRate, settings.optimization.learningRate);
  settings.optimization.warmupSteps = Math.min(
    settings.optimization.warmupSteps,
    Math.max(1, Math.floor(settings.optimization.steps / 10)),
  );
  return settings;
}
