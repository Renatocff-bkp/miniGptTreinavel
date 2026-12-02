import { nextTokenDistribution, TokenProbability } from "../../domain/generation/Sampler";
import { LoadedModel } from "../model/ModelCheckpoint";

export type InspectedToken = {
  position: number;
  id: number;
  text: string;
  embeddingPreview: number[];
  embeddingNorm: number;
  similarTokens: { text: string; similarity: number }[];
};

export type AttentionHeadView = {
  layer: number;
  head: number;
  weightsFromLastToken: number[];
};

export type InspectionReport = {
  prompt: string;
  tokens: InspectedToken[];
  embeddingDim: number;
  contextSize: number;
  attention: AttentionHeadView[];
  nextTokens: (TokenProbability & { text: string })[];
};

export type InspectionSettings = {
  prompt: string;
  previewDimensions: number;
  similarTokenCount: number;
  topNextTokens: number;
};

export class InspectModel {
  constructor(private readonly loaded: LoadedModel) {}

  execute(settings: InspectionSettings): InspectionReport {
    const { model, tokenizer } = this.loaded;
    const unknown = tokenizer.unknownCharacters(settings.prompt);
    const prompt = Array.from(settings.prompt)
      .filter((character) => !unknown.includes(character))
      .join("");
    if (prompt.length === 0) {
      throw new Error("O prompt não tem nenhum caractere conhecido pelo vocabulário do modelo.");
    }

    const ids = tokenizer.encode(prompt).slice(-model.config.contextSize);
    model.setTraining(false);
    const trace = model.forwardWithTrace(ids);
    const lastPosition = ids.length - 1;

    const tokens = ids.map((id, position) => {
      const vector = trace.tokenEmbeddings.row(position);
      return {
        position,
        id,
        text: tokenizer.tokenText(id),
        embeddingPreview: Array.from(vector.subarray(0, settings.previewDimensions)),
        embeddingNorm: Math.hypot(...vector),
        similarTokens: this.mostSimilarTokens(id, settings.similarTokenCount),
      };
    });

    const attention = trace.attentionByLayer.flatMap((heads, layer) =>
      heads.map((weights, head) => ({ layer, head, weightsFromLastToken: Array.from(weights.row(lastPosition)) })),
    );

    const nextTokens = nextTokenDistribution(trace.logits.row(lastPosition), { temperature: 1, topK: settings.topNextTokens }).map(
      (entry) => ({ ...entry, text: tokenizer.tokenText(entry.id) }),
    );

    return {
      prompt: tokenizer.decode(ids),
      tokens,
      embeddingDim: model.config.embeddingDim,
      contextSize: model.config.contextSize,
      attention,
      nextTokens,
    };
  }

  private mostSimilarTokens(id: number, count: number): { text: string; similarity: number }[] {
    const { model, tokenizer } = this.loaded;
    const embedding = model.tokenEmbedding;
    const reference = embedding.vectorOf(id);
    return Array.from({ length: embedding.vocabSize }, (_, otherId) => otherId)
      .filter((otherId) => otherId !== id)
      .map((otherId) => ({ text: tokenizer.tokenText(otherId), similarity: cosineSimilarity(reference, embedding.vectorOf(otherId)) }))
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, count);
  }
}

function cosineSimilarity(a: Float64Array, b: Float64Array): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let index = 0; index < a.length; index++) {
    dot += a[index]! * b[index]!;
    normA += a[index]! ** 2;
    normB += b[index]! ** 2;
  }
  return dot / (Math.sqrt(normA * normB) || 1);
}
