export type BestPoint = {
  step: number;
  trainLoss: number;
  validationLoss: number;
};

export class EarlyStopping {
  private bestPoint: BestPoint = { step: 0, trainLoss: Infinity, validationLoss: Infinity };
  private evaluationsWithoutImprovement = 0;

  constructor(
    private readonly patience: number,
    private readonly minImprovement = 1e-4,
  ) {}

  get best(): BestPoint {
    return this.bestPoint;
  }

  get shouldStop(): boolean {
    return this.evaluationsWithoutImprovement >= this.patience;
  }

  record(point: BestPoint): boolean {
    const improved = point.validationLoss < this.bestPoint.validationLoss - this.minImprovement;
    if (improved) {
      this.bestPoint = { ...point };
      this.evaluationsWithoutImprovement = 0;
    } else {
      this.evaluationsWithoutImprovement++;
    }
    return improved;
  }
}
