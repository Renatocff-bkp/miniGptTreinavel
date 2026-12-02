export type TrainingStarted = {
  parameterCount: number;
  vocabSize: number;
  trainTokens: number;
  validationTokens: number;
  baselineLoss: number;
  totalSteps: number;
  tokenizerKind: string;
  workerCount: number;
};

export type EvaluationPoint = {
  step: number;
  trainLoss: number;
  validationLoss: number;
  learningRate: number;
  gradientNorm: number;
  elapsedMs: number;
  improved: boolean;
};

export interface TrainingObserver {
  onStart(event: TrainingStarted): void;
  onStep?(step: number, batchLoss: number): void;
  onEvaluation(point: EvaluationPoint): void;
  onEarlyStop(step: number, patience: number): void;
}
