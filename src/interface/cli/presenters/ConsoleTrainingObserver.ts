import { EvaluationPoint, TrainingObserver, TrainingStarted } from "../../../application/ports/TrainingObserver";
import { duration, heading } from "./format";

export class ConsoleTrainingObserver implements TrainingObserver {
  private totalSteps = 0;
  private lastProgressAt = 0;

  onStart(event: TrainingStarted): void {
    this.totalSteps = event.totalSteps;
    console.log(heading("Treinando o TinyGPT"));
    console.log(`Tokenizador ............ ${event.tokenizerKind}`);
    console.log(`Vocabulário (N classes)  ${event.vocabSize}`);
    console.log(`Parâmetros treináveis .. ${event.parameterCount.toLocaleString("pt-BR")}`);
    console.log(`Threads de treino ...... ${event.workerCount}`);
    console.log(
      `Tokens treino/validação  ${event.trainTokens.toLocaleString("pt-BR")} / ${event.validationTokens.toLocaleString("pt-BR")}`,
    );
    console.log(`Loss esperada sem treino ln(${event.vocabSize}) = ${event.baselineLoss.toFixed(4)}`);
    console.log("");
    console.log("  passo |  treino | validação |   gap  |    lr    | tempo");
  }

  onStep(step: number, batchLoss: number): void {
    if (!process.stdout.isTTY) return;
    const now = Date.now();
    if (now - this.lastProgressAt < 250) return;
    this.lastProgressAt = now;
    process.stdout.write(`\r  ${String(step).padStart(5)} / ${this.totalSteps}  loss do lote=${batchLoss.toFixed(4)}   `);
  }

  onEvaluation(point: EvaluationPoint): void {
    if (process.stdout.isTTY) process.stdout.write("\r" + " ".repeat(60) + "\r");
    const gap = point.validationLoss - point.trainLoss;
    const marker = point.improved ? "  ✔ checkpoint salvo" : "";
    console.log(
      `  ${String(point.step).padStart(5)} | ${point.trainLoss.toFixed(4).padStart(7)} | ${point.validationLoss.toFixed(4).padStart(9)} | ${gap
        .toFixed(3)
        .padStart(6)} | ${point.learningRate.toExponential(2).padStart(8)} | ${duration(point.elapsedMs).padStart(5)}${marker}`,
    );
  }

  onEarlyStop(step: number, patience: number): void {
    console.log(
      `\nParada antecipada no passo ${step}: a validação não melhorou em ${patience} avaliações seguidas (sinal de overfitting).`,
    );
  }
}
