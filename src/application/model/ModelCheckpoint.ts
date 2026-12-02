import { ModelConfig } from "../../domain/model/ModelConfig";
import { TinyGPT } from "../../domain/model/TinyGPT";
import { restoreTokenizer } from "../../domain/tokenizer/TokenizerFactory";
import { Tokenizer, TokenizerSnapshot } from "../../domain/tokenizer/Tokenizer";

export const CHECKPOINT_FORMAT_VERSION = 1;

export type TrainingMetadata = {
  trainedAt: string;
  step: number;
  trainLoss: number;
  validationLoss: number;
  trainTokens: number;
  validationTokens: number;
  settings: Record<string, unknown>;
};

export type ModelCheckpoint = {
  formatVersion: number;
  model: ModelConfig;
  tokenizer: TokenizerSnapshot;
  training: TrainingMetadata;
  parameters: Record<string, number[]>;
};

export type LoadedModel = {
  model: TinyGPT;
  tokenizer: Tokenizer;
  checkpoint: ModelCheckpoint;
};

export function createCheckpoint(model: TinyGPT, tokenizer: Tokenizer, training: TrainingMetadata): ModelCheckpoint {
  return {
    formatVersion: CHECKPOINT_FORMAT_VERSION,
    model: { ...model.config },
    tokenizer: tokenizer.snapshot(),
    training,
    parameters: Object.fromEntries(model.parameters().map((parameter) => [parameter.name, Array.from(parameter.value.data)])),
  };
}

export function restoreFromCheckpoint(checkpoint: ModelCheckpoint): LoadedModel {
  if (checkpoint.formatVersion !== CHECKPOINT_FORMAT_VERSION) {
    throw new Error(`Formato de checkpoint ${checkpoint.formatVersion} não suportado; esperado ${CHECKPOINT_FORMAT_VERSION}.`);
  }
  const tokenizer = restoreTokenizer(checkpoint.tokenizer);
  if (tokenizer.vocabSize !== checkpoint.model.vocabSize) {
    throw new Error(`O tokenizador tem ${tokenizer.vocabSize} tokens, mas o modelo espera ${checkpoint.model.vocabSize}.`);
  }
  const model = new TinyGPT(checkpoint.model);
  for (const parameter of model.parameters()) {
    const values = checkpoint.parameters[parameter.name];
    if (!values || values.length !== parameter.size) {
      throw new Error(`O checkpoint não tem o parâmetro "${parameter.name}" ou ele está com tamanho errado.`);
    }
    parameter.value.data.set(values);
  }
  return { model, tokenizer, checkpoint };
}
