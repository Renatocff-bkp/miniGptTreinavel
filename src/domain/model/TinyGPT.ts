import { Dropout } from "../nn/Dropout";
import { LayerNorm } from "../nn/LayerNorm";
import { Linear } from "../nn/Linear";
import { Parameter, prefixParameters } from "../nn/Parameter";
import { PositionalEmbedding } from "../nn/PositionalEmbedding";
import { TokenEmbedding } from "../nn/TokenEmbedding";
import { TransformerBlock } from "../nn/TransformerBlock";
import { SeededRandom } from "../random/SeededRandom";
import { Tensor } from "../tensor/Tensor";
import { ModelConfig, validateModelConfig } from "./ModelConfig";

export type ForwardTrace = {
  tokenEmbeddings: Tensor;
  positionEmbeddings: Tensor;
  blockOutputs: Tensor[];
  attentionByLayer: Tensor[][];
  logits: Tensor;
};

export class TinyGPT {
  readonly config: ModelConfig;
  readonly tokenEmbedding: TokenEmbedding;
  readonly positionalEmbedding: PositionalEmbedding;
  readonly blocks: TransformerBlock[];
  private readonly embeddingDropout: Dropout;
  private readonly finalNorm: LayerNorm;
  private readonly languageModelHead: Linear;
  private cachedParameters: Parameter[] | null = null;
  private cachedDropouts: Dropout[] | null = null;

  constructor(config: ModelConfig) {
    this.config = validateModelConfig({ ...config });
    const random = new SeededRandom(config.seed);
    const residualInitStd = 0.02 / Math.sqrt(2 * config.layerCount);

    this.tokenEmbedding = new TokenEmbedding(config.vocabSize, config.embeddingDim, random);
    this.positionalEmbedding = new PositionalEmbedding(config.contextSize, config.embeddingDim, random);
    this.embeddingDropout = new Dropout(config.dropoutRate);
    this.blocks = Array.from(
      { length: config.layerCount },
      () =>
        new TransformerBlock(
          {
            dimension: config.embeddingDim,
            headCount: config.headCount,
            hiddenMultiplier: config.hiddenMultiplier,
            dropoutRate: config.dropoutRate,
            residualInitStd,
          },
          random,
        ),
    );
    this.finalNorm = new LayerNorm(config.embeddingDim);
    this.languageModelHead = new Linear(config.embeddingDim, config.vocabSize, random);
    this.setTraining(false);
  }

  setTraining(training: boolean): void {
    this.dropoutLayers().forEach((dropout) => dropout.setTraining(training));
  }

  reseedDropout(seed: number): void {
    this.dropoutLayers().forEach((dropout, index) => dropout.reseed(seed * 7919 + index * 104729 + 1));
  }

  forward(ids: readonly number[]): Tensor {
    return this.forwardWithTrace(ids).logits;
  }

  forwardWithTrace(ids: readonly number[]): ForwardTrace {
    if (ids.length === 0) {
      throw new Error("O TinyGPT precisa de pelo menos um token.");
    }
    if (ids.length > this.config.contextSize) {
      throw new Error(`Recebidos ${ids.length} tokens, mas a janela de contexto comporta ${this.config.contextSize}.`);
    }

    const tokenEmbeddings = this.tokenEmbedding.forward(ids);
    const positionEmbeddings = this.positionalEmbedding.forward(ids.length);
    let hidden = this.embeddingDropout.forward(tokenEmbeddings.add(positionEmbeddings));
    const blockOutputs: Tensor[] = [];
    const attentionByLayer: Tensor[][] = [];

    for (const block of this.blocks) {
      hidden = block.forward(hidden);
      blockOutputs.push(hidden);
      attentionByLayer.push(block.attention.attentionWeights());
    }

    const logits = this.languageModelHead.forward(this.finalNorm.forward(hidden));
    return { tokenEmbeddings, positionEmbeddings, blockOutputs, attentionByLayer, logits };
  }

  backward(gradLogits: Tensor): void {
    let grad = this.languageModelHead.backward(gradLogits);
    grad = this.finalNorm.backward(grad);
    for (let index = this.blocks.length - 1; index >= 0; index--) {
      grad = this.blocks[index]!.backward(grad);
    }
    grad = this.embeddingDropout.backward(grad);
    this.positionalEmbedding.backward(grad);
    this.tokenEmbedding.backward(grad);
  }

  parameters(): Parameter[] {
    this.cachedParameters ??= [
      ...prefixParameters("tokenEmbedding", this.tokenEmbedding.parameters()),
      ...prefixParameters("positionalEmbedding", this.positionalEmbedding.parameters()),
      ...this.blocks.flatMap((block, index) => prefixParameters(`blocks.${index}`, block.parameters())),
      ...prefixParameters("finalNorm", this.finalNorm.parameters()),
      ...prefixParameters("languageModelHead", this.languageModelHead.parameters()),
    ];
    return this.cachedParameters;
  }

  zeroGrad(): void {
    this.parameters().forEach((parameter) => parameter.zeroGrad());
  }

  parameterCount(): number {
    return this.parameters().reduce((total, parameter) => total + parameter.size, 0);
  }

  private dropoutLayers(): Dropout[] {
    this.cachedDropouts ??= [this.embeddingDropout, ...this.blocks.flatMap((block) => block.dropoutLayers())];
    return this.cachedDropouts;
  }
}
