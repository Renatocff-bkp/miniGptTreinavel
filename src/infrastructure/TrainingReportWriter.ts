import fs from "node:fs";
import path from "node:path";

import { TrainingResult, TrainingSettings } from "../application/use-cases/TrainModel";

export type GenerationSample = {
  prompt: string;
  completion: string;
};

export type TrainingReport = {
  settings: TrainingSettings;
  result: TrainingResult;
  samples: GenerationSample[];
};

export class TrainingReportWriter {
  constructor(private readonly checkpointPath: string) {}

  write(report: TrainingReport): { markdownPath: string; historyPath: string } {
    const directory = path.dirname(this.checkpointPath);
    const baseName = path.basename(this.checkpointPath, path.extname(this.checkpointPath));
    const markdownPath = path.join(directory, `${baseName}-report.md`);
    const historyPath = path.join(directory, `${baseName}-history.csv`);
    fs.mkdirSync(directory, { recursive: true });
    fs.writeFileSync(markdownPath, renderMarkdown(report), "utf8");
    fs.writeFileSync(historyPath, renderCsv(report.result), "utf8");
    return { markdownPath, historyPath };
  }
}

function renderCsv(result: TrainingResult): string {
  const header = "step,train_loss,validation_loss,learning_rate,gradient_norm,elapsed_ms";
  const rows = result.history.map((point) =>
    [
      point.step,
      point.trainLoss.toFixed(5),
      point.validationLoss.toFixed(5),
      point.learningRate.toExponential(3),
      point.gradientNorm.toFixed(4),
      point.elapsedMs,
    ].join(","),
  );
  return [header, ...rows].join("\n") + "\n";
}

function renderMarkdown({ settings, result, samples }: TrainingReport): string {
  const { architecture, optimization, evaluation, tokenizer } = settings;
  const lines = [
    "# Relatório de treino do TinyGPT",
    "",
    `Gerado em ${new Date().toISOString()} pelo comando \`npm run train\`.`,
    "",
    "## Resumo",
    "",
    "| Métrica | Valor |",
    "| --- | --- |",
    `| Tokenizador | ${result.tokenizerKind} |`,
    `| Vocabulário (N classes) | ${result.vocabSize} |`,
    `| Parâmetros treináveis | ${result.parameterCount.toLocaleString("pt-BR")} |`,
    `| Tokens de treino / validação | ${result.trainTokens.toLocaleString("pt-BR")} / ${result.validationTokens.toLocaleString("pt-BR")} |`,
    `| Loss de referência ln(N) | ${result.baselineLoss.toFixed(4)} |`,
    `| Melhor loss de validação | ${result.bestValidationLoss.toFixed(4)} (passo ${result.bestStep}) |`,
    `| Loss de treino nesse passo | ${result.bestTrainLoss.toFixed(4)} |`,
    `| Perplexidade de validação | ${Math.exp(result.bestValidationLoss).toFixed(2)} |`,
    `| Passos executados | ${result.stepsRun} de ${optimization.steps}${result.stoppedEarly ? " (parada antecipada)" : ""} |`,
    `| Duração | ${(result.durationMs / 1000).toFixed(1)} s |`,
    "",
    "## Hiperparâmetros",
    "",
    "| Grupo | Configuração |",
    "| --- | --- |",
    `| Arquitetura | contexto=${architecture.contextSize}, dim=${architecture.embeddingDim}, cabeças=${architecture.headCount}, camadas=${architecture.layerCount}, ffn=${architecture.hiddenMultiplier}x, dropout=${architecture.dropoutRate}, seed=${architecture.seed} |`,
    `| Tokenizador | tipo=${tokenizer.kind}${tokenizer.kind === "bpe" ? `, vocabulário alvo=${tokenizer.bpeVocabSize}` : ""} |`,
    `| Otimização | AdamW, lr=${optimization.learningRate}, lr mínimo=${optimization.minLearningRate}, warmup=${optimization.warmupSteps}, batch=${optimization.batchSize}, weight decay=${optimization.weightDecay}, clip=${optimization.gradientClip} |`,
    `| Avaliação | a cada ${evaluation.interval} passos, ${evaluation.windows} janelas, paciência=${evaluation.patience} |`,
    "",
    "## Curva de loss",
    "",
    "| Passo | Loss treino | Loss validação | Gap | LR | Melhor? |",
    "| ---: | ---: | ---: | ---: | ---: | :---: |",
    ...result.history.map(
      (point) =>
        `| ${point.step} | ${point.trainLoss.toFixed(4)} | ${point.validationLoss.toFixed(4)} | ${(point.validationLoss - point.trainLoss).toFixed(4)} | ${point.learningRate.toExponential(2)} | ${point.improved ? "✔" : ""} |`,
    ),
    "",
    "## Amostras geradas pelo melhor checkpoint",
    "",
    ...samples.flatMap((sample) => [`**Prompt:** \`${sample.prompt}\``, "", "```text", sample.prompt + sample.completion, "```", ""]),
  ];
  return lines.join("\n");
}
