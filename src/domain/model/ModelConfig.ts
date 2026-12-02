export type ModelConfig = {
  vocabSize: number;
  contextSize: number;
  embeddingDim: number;
  headCount: number;
  layerCount: number;
  hiddenMultiplier: number;
  dropoutRate: number;
  seed: number;
};

export function validateModelConfig(config: ModelConfig): ModelConfig {
  const positiveIntegers: (keyof ModelConfig)[] = [
    "vocabSize",
    "contextSize",
    "embeddingDim",
    "headCount",
    "layerCount",
    "hiddenMultiplier",
  ];
  for (const field of positiveIntegers) {
    const value = config[field];
    if (!Number.isInteger(value) || value <= 0) {
      throw new Error(`A configuração "${field}" precisa ser um inteiro positivo, recebido ${value}.`);
    }
  }
  if (config.embeddingDim % config.headCount !== 0) {
    throw new Error(`embeddingDim (${config.embeddingDim}) precisa ser divisível por headCount (${config.headCount}).`);
  }
  if (config.dropoutRate < 0 || config.dropoutRate >= 1) {
    throw new Error(`dropoutRate precisa estar em [0, 1), recebido ${config.dropoutRate}.`);
  }
  return config;
}
