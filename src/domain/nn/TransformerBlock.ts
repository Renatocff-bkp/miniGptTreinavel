import { SeededRandom } from "../random/SeededRandom";
import { Tensor } from "../tensor/Tensor";
import { CausalSelfAttention } from "./CausalSelfAttention";
import { Dropout } from "./Dropout";
import { FeedForward } from "./FeedForward";
import { Layer } from "./Layer";
import { LayerNorm } from "./LayerNorm";
import { Parameter, prefixParameters } from "./Parameter";

export type TransformerBlockOptions = {
  dimension: number;
  headCount: number;
  hiddenMultiplier: number;
  dropoutRate: number;
  residualInitStd: number;
};

export class TransformerBlock implements Layer {
  readonly attention: CausalSelfAttention;
  private readonly attentionNorm: LayerNorm;
  private readonly attentionDropout: Dropout;
  private readonly feedForwardNorm: LayerNorm;
  private readonly feedForward: FeedForward;
  private readonly feedForwardDropout: Dropout;

  constructor(options: TransformerBlockOptions, random: SeededRandom) {
    this.attentionNorm = new LayerNorm(options.dimension);
    this.attention = new CausalSelfAttention(options.dimension, options.headCount, random, options.residualInitStd);
    this.attentionDropout = new Dropout(options.dropoutRate);
    this.feedForwardNorm = new LayerNorm(options.dimension);
    this.feedForward = new FeedForward(options.dimension, options.hiddenMultiplier, random, options.residualInitStd);
    this.feedForwardDropout = new Dropout(options.dropoutRate);
  }

  dropoutLayers(): Dropout[] {
    return [this.attentionDropout, this.feedForwardDropout];
  }

  forward(input: Tensor): Tensor {
    const attended = this.attentionDropout.forward(this.attention.forward(this.attentionNorm.forward(input)));
    const afterAttention = input.add(attended);
    const transformed = this.feedForwardDropout.forward(this.feedForward.forward(this.feedForwardNorm.forward(afterAttention)));
    return afterAttention.add(transformed);
  }

  backward(gradOutput: Tensor): Tensor {
    const gradThroughFeedForward = this.feedForwardNorm.backward(this.feedForward.backward(this.feedForwardDropout.backward(gradOutput)));
    const gradAfterAttention = gradOutput.add(gradThroughFeedForward);
    const gradThroughAttention = this.attentionNorm.backward(this.attention.backward(this.attentionDropout.backward(gradAfterAttention)));
    return gradAfterAttention.add(gradThroughAttention);
  }

  parameters(): Parameter[] {
    return [
      ...prefixParameters("attentionNorm", this.attentionNorm.parameters()),
      ...prefixParameters("attention", this.attention.parameters()),
      ...prefixParameters("feedForwardNorm", this.feedForwardNorm.parameters()),
      ...prefixParameters("feedForward", this.feedForward.parameters()),
    ];
  }
}
