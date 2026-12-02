import { uniformBaselineLoss } from "../../domain/loss/CrossEntropy";
import { ModelConfig } from "../../domain/model/ModelConfig";
import { TinyGPT } from "../../domain/model/TinyGPT";
import { AdamW } from "../../domain/optim/AdamW";
import { clipGradientNorm } from "../../domain/optim/gradients";
import { learningRateAt } from "../../domain/optim/LearningRateSchedule";
import { SeededRandom } from "../../domain/random/SeededRandom";
import { TokenizerTrainingOptions, trainTokenizer } from "../../domain/tokenizer/TokenizerFactory";
import { Tokenizer } from "../../domain/tokenizer/Tokenizer";
import { randomWindow, randomWindows, TrainingWindow } from "../data/Windows";
import { createCheckpoint } from "../model/ModelCheckpoint";
import { BatchEngine, BatchEngineFactory } from "../ports/BatchEngine";
import { CheckpointRepository } from "../ports/CheckpointRepository";
import { CorpusRepository } from "../ports/CorpusRepository";
import { EvaluationPoint, TrainingObserver } from "../ports/TrainingObserver";
import { SeededWindow } from "../training/BatchComputation";
import { EarlyStopping } from "../training/EarlyStopping";

export type ArchitectureSettings = Omit<ModelConfig, "vocabSize">;

export type OptimizationSettings = {
  steps: number;
  batchSize: number;
  learningRate: number;
  minLearningRate: number;
  warmupSteps: number;
  weightDecay: number;
  gradientClip: number;
};

export type EvaluationSettings = {
  interval: number;
  windows: number;
  patience: number;
};

export type TrainingSettings = {
  architecture: ArchitectureSettings;
  tokenizer: TokenizerTrainingOptions;
  optimization: OptimizationSettings;
  evaluation: EvaluationSettings;
};

export type TrainingResult = {
  history: EvaluationPoint[];
  bestStep: number;
  bestValidationLoss: number;
  bestTrainLoss: number;
  stepsRun: number;
  stoppedEarly: boolean;
  durationMs: number;
  parameterCount: number;
  vocabSize: number;
  baselineLoss: number;
  trainTokens: number;
  validationTokens: number;
  tokenizerKind: string;
  checkpointPath: string;
  workerCount: number;
};

type TrainingRun = {
  model: TinyGPT;
  engine: BatchEngine;
  optimizer: AdamW;
  sampler: SeededRandom;
  data: PreparedData;
  settings: TrainingSettings;
};

type PreparedData = {
  tokenizer: Tokenizer;
  trainIds: number[];
  validationIds: number[];
  trainProbe: TrainingWindow[];
  validationProbe: TrainingWindow[];
};

export class TrainModel {
  constructor(
    private readonly corpus: CorpusRepository,
    private readonly checkpoints: CheckpointRepository,
    private readonly observer: TrainingObserver,
    private readonly createBatchEngine: BatchEngineFactory,
  ) {}

  async execute(settings: TrainingSettings): Promise<TrainingResult> {
    const startedAt = Date.now();
    const data = this.prepareData(settings);
    const model = new TinyGPT({ ...settings.architecture, vocabSize: data.tokenizer.vocabSize });
    const engine = this.createBatchEngine(model);
    const optimizer = new AdamW({ weightDecay: settings.optimization.weightDecay });
    const earlyStopping = new EarlyStopping(settings.evaluation.patience);
    const run: TrainingRun = { model, engine, optimizer, sampler: new SeededRandom(settings.architecture.seed + 1), data, settings };
    const history: EvaluationPoint[] = [];
    let stepsRun = 0;
    let stoppedEarly = false;

    this.announceStart(model, data, settings, engine);

    const evaluate = async (step: number, learningRate: number, gradientNorm: number): Promise<void> => {
      const trainLoss = await engine.measureLoss(data.trainProbe);
      const validationLoss = await engine.measureLoss(data.validationProbe);
      const improved = earlyStopping.record({ step, trainLoss, validationLoss });
      const point = { step, trainLoss, validationLoss, learningRate, gradientNorm, elapsedMs: Date.now() - startedAt, improved };
      history.push(point);
      if (improved) this.saveCheckpoint(model, data, settings, point);
      this.observer.onEvaluation(point);
    };

    try {
      await evaluate(0, 0, 0);
      for (let step = 1; step <= settings.optimization.steps; step++) {
        const { batchLoss, learningRate, gradientNorm } = await this.trainStep(step, run);
        stepsRun = step;
        this.observer.onStep?.(step, batchLoss);

        if (step % settings.evaluation.interval === 0 || step === settings.optimization.steps) {
          await evaluate(step, learningRate, gradientNorm);
          if (earlyStopping.shouldStop) {
            stoppedEarly = true;
            this.observer.onEarlyStop(step, settings.evaluation.patience);
            break;
          }
        }
      }
    } finally {
      await engine.close();
    }

    const best = earlyStopping.best;
    return {
      history,
      bestStep: best.step,
      bestValidationLoss: best.validationLoss,
      bestTrainLoss: best.trainLoss,
      stepsRun,
      stoppedEarly,
      durationMs: Date.now() - startedAt,
      parameterCount: model.parameterCount(),
      vocabSize: data.tokenizer.vocabSize,
      baselineLoss: uniformBaselineLoss(data.tokenizer.vocabSize),
      trainTokens: data.trainIds.length,
      validationTokens: data.validationIds.length,
      tokenizerKind: data.tokenizer.kind,
      checkpointPath: this.checkpoints.location(),
      workerCount: engine.workerCount,
    };
  }

  private prepareData(settings: TrainingSettings): PreparedData {
    const { train, validation } = this.corpus.readProcessed();
    const tokenizer = trainTokenizer(train, settings.tokenizer, validation);
    const trainIds = tokenizer.encode(train);
    const validationIds = tokenizer.encode(validation);
    const probeRandom = new SeededRandom(settings.architecture.seed + 2);
    const { contextSize } = settings.architecture;
    return {
      tokenizer,
      trainIds,
      validationIds,
      trainProbe: randomWindows(trainIds, contextSize, settings.evaluation.windows, probeRandom),
      validationProbe: randomWindows(validationIds, contextSize, settings.evaluation.windows, probeRandom),
    };
  }

  private async trainStep(step: number, run: TrainingRun): Promise<{ batchLoss: number; learningRate: number; gradientNorm: number }> {
    const { model, engine, optimizer, sampler, data, settings } = run;
    const { optimization, architecture } = settings;
    const batch: SeededWindow[] = Array.from({ length: optimization.batchSize }, (_, sample) => ({
      ...randomWindow(data.trainIds, architecture.contextSize, sampler),
      dropoutSeed: step * optimization.batchSize + sample,
    }));

    const batchLoss = await engine.computeGradients(batch);
    const parameters = model.parameters();
    const gradientNorm = clipGradientNorm(parameters, optimization.gradientClip);
    const learningRate = learningRateAt(step - 1, {
      peakLearningRate: optimization.learningRate,
      minLearningRate: optimization.minLearningRate,
      warmupSteps: optimization.warmupSteps,
      totalSteps: optimization.steps,
    });
    optimizer.step(parameters, learningRate);
    return { batchLoss, learningRate, gradientNorm };
  }

  private announceStart(model: TinyGPT, data: PreparedData, settings: TrainingSettings, engine: BatchEngine): void {
    this.observer.onStart({
      parameterCount: model.parameterCount(),
      vocabSize: data.tokenizer.vocabSize,
      trainTokens: data.trainIds.length,
      validationTokens: data.validationIds.length,
      baselineLoss: uniformBaselineLoss(data.tokenizer.vocabSize),
      totalSteps: settings.optimization.steps,
      tokenizerKind: data.tokenizer.kind,
      workerCount: engine.workerCount,
    });
  }

  private saveCheckpoint(model: TinyGPT, data: PreparedData, settings: TrainingSettings, point: EvaluationPoint): void {
    this.checkpoints.save(
      createCheckpoint(model, data.tokenizer, {
        trainedAt: new Date().toISOString(),
        step: point.step,
        trainLoss: point.trainLoss,
        validationLoss: point.validationLoss,
        trainTokens: data.trainIds.length,
        validationTokens: data.validationIds.length,
        settings: { tokenizer: settings.tokenizer, optimization: settings.optimization, evaluation: settings.evaluation },
      }),
    );
  }
}
