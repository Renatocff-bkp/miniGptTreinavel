import { uniformBaselineLoss } from "../../domain/loss/CrossEntropy";
import { consecutiveWindows } from "../data/Windows";
import { LoadedModel } from "../model/ModelCheckpoint";
import { ProcessedCorpus } from "../ports/CorpusRepository";
import { estimateLoss, LossEstimate } from "../training/LossEstimator";

export type SplitEvaluation = LossEstimate & {
  perplexity: number;
  bitsPerToken: number;
  bitsPerCharacter: number;
};

export type EvaluationReport = {
  vocabSize: number;
  train: SplitEvaluation;
  validation: SplitEvaluation;
  uniformBaseline: number;
  unigramBaseline: number;
  generalizationGap: number;
};

export class EvaluateModel {
  constructor(private readonly loaded: LoadedModel) {}

  execute(corpus: ProcessedCorpus): EvaluationReport {
    const { model, tokenizer } = this.loaded;
    const trainIds = tokenizer.encode(corpus.train);
    const validationIds = tokenizer.encode(corpus.validation);
    const contextSize = model.config.contextSize;

    const train = describe(estimateLoss(model, consecutiveWindows(trainIds, contextSize)), corpus.train);
    const validation = describe(estimateLoss(model, consecutiveWindows(validationIds, contextSize)), corpus.validation);

    return {
      vocabSize: tokenizer.vocabSize,
      train,
      validation,
      uniformBaseline: uniformBaselineLoss(tokenizer.vocabSize),
      unigramBaseline: unigramCrossEntropy(trainIds, validationIds, tokenizer.vocabSize),
      generalizationGap: validation.loss - train.loss,
    };
  }
}

function describe(estimate: LossEstimate, text: string): SplitEvaluation {
  const characters = Math.max(1, Array.from(text).length - 1);
  return {
    ...estimate,
    perplexity: Math.exp(estimate.loss),
    bitsPerToken: estimate.loss / Math.LN2,
    bitsPerCharacter: (estimate.loss * estimate.tokens) / characters / Math.LN2,
  };
}

function unigramCrossEntropy(trainIds: readonly number[], evaluationIds: readonly number[], vocabSize: number): number {
  const counts = new Float64Array(vocabSize).fill(1);
  trainIds.forEach((id) => counts[id]!++);
  const total = trainIds.length + vocabSize;
  const loss = evaluationIds.reduce((sum, id) => sum - Math.log(counts[id]! / total), 0);
  return loss / Math.max(1, evaluationIds.length);
}
