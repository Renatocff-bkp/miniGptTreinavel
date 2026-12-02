export type LearningRateSchedule = {
  peakLearningRate: number;
  minLearningRate: number;
  warmupSteps: number;
  totalSteps: number;
};

export function learningRateAt(step: number, schedule: LearningRateSchedule): number {
  const { peakLearningRate, minLearningRate, warmupSteps, totalSteps } = schedule;
  if (step < warmupSteps) {
    return (peakLearningRate * (step + 1)) / warmupSteps;
  }
  const decaySteps = Math.max(1, totalSteps - warmupSteps);
  const progress = Math.min(1, (step - warmupSteps) / decaySteps);
  const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
  return minLearningRate + (peakLearningRate - minLearningRate) * cosine;
}
