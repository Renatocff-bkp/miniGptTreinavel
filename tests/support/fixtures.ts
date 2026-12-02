import { ModelConfig } from "../../src/domain/model/ModelConfig";
import { TinyGPT } from "../../src/domain/model/TinyGPT";

export const TINY_CONFIG: ModelConfig = {
  vocabSize: 11,
  contextSize: 8,
  embeddingDim: 8,
  headCount: 2,
  layerCount: 2,
  hiddenMultiplier: 2,
  dropoutRate: 0,
  seed: 7,
};

export function tinyModel(overrides: Partial<ModelConfig> = {}): TinyGPT {
  return new TinyGPT({ ...TINY_CONFIG, ...overrides });
}

export const SAMPLE_CORPUS = {
  train: "o gato dorme no sofá.\n\no cão dorme no tapete.\n\no gato come peixe.\n\no cão come ração.\n",
  validation: "o gato dorme no tapete.\n",
};
