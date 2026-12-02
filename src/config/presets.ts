import { TrainingSettings } from "../application/use-cases/TrainModel";

export type PresetName = "quick" | "default" | "large";

const DEFAULT_PRESET: TrainingSettings = {
  architecture: {
    contextSize: 64,
    embeddingDim: 64,
    headCount: 4,
    layerCount: 2,
    hiddenMultiplier: 4,
    dropoutRate: 0.1,
    seed: 42,
  },
  tokenizer: { kind: "char", bpeVocabSize: 256 },
  optimization: {
    steps: 2000,
    batchSize: 16,
    learningRate: 3e-3,
    minLearningRate: 3e-4,
    warmupSteps: 100,
    weightDecay: 0.05,
    gradientClip: 1,
  },
  evaluation: { interval: 100, windows: 48, patience: 6 },
};

export const TRAINING_PRESETS: Record<PresetName, TrainingSettings> = {
  quick: {
    architecture: { ...DEFAULT_PRESET.architecture, contextSize: 48, embeddingDim: 48, headCount: 4, layerCount: 2 },
    tokenizer: DEFAULT_PRESET.tokenizer,
    optimization: { ...DEFAULT_PRESET.optimization, steps: 600, warmupSteps: 50 },
    evaluation: { interval: 50, windows: 32, patience: 4 },
  },
  default: DEFAULT_PRESET,
  large: {
    architecture: { ...DEFAULT_PRESET.architecture, contextSize: 96, embeddingDim: 96, headCount: 4, layerCount: 3 },
    tokenizer: DEFAULT_PRESET.tokenizer,
    optimization: { ...DEFAULT_PRESET.optimization, steps: 4000, learningRate: 2e-3, minLearningRate: 2e-4, warmupSteps: 200 },
    evaluation: { interval: 200, windows: 48, patience: 6 },
  },
};

export function isPresetName(value: string): value is PresetName {
  return value in TRAINING_PRESETS;
}

export const GENERATION_DEFAULTS = {
  maxNewTokens: 240,
  temperature: 0.8,
  topK: 12,
  seed: 42,
  stopSequence: "\n\n",
};

export const PREPARE_DEFAULTS = {
  validationEvery: 10,
};

export const REPORT_SAMPLE_PROMPTS = ["A atenção permite", "O embedding de um token", "Era uma vez"];
