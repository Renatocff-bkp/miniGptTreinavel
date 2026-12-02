export type SourceDocument = {
  name: string;
  content: string;
};

export type CorpusSplit = {
  train: string;
  validation: string;
  trainParagraphs: number;
  validationParagraphs: number;
};

export function splitIntoParagraphs(content: string): string[] {
  return content
    .split(/\n\s*\n/)
    .map((paragraph) => paragraph.trim())
    .filter((paragraph) => paragraph.length > 0);
}

export function splitCorpus(documents: readonly SourceDocument[], validationEvery: number): CorpusSplit {
  if (!Number.isInteger(validationEvery) || validationEvery < 2) {
    throw new Error(`validationEvery precisa ser um inteiro >= 2, recebido ${validationEvery}.`);
  }
  const train: string[] = [];
  const validation: string[] = [];

  for (const document of documents) {
    splitIntoParagraphs(document.content).forEach((paragraph, index) => {
      const isValidation = index % validationEvery === validationEvery - 1;
      (isValidation ? validation : train).push(paragraph);
    });
  }

  if (train.length === 0 || validation.length === 0) {
    throw new Error(
      `O corpus precisa de pelo menos ${validationEvery} parágrafos para gerar treino e validação (encontrados ${train.length + validation.length}).`,
    );
  }

  return {
    train: train.join("\n\n") + "\n",
    validation: validation.join("\n\n") + "\n",
    trainParagraphs: train.length,
    validationParagraphs: validation.length,
  };
}
