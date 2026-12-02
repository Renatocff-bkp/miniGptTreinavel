import { SeededRandom } from "../random/SeededRandom";
import { Tensor } from "../tensor/Tensor";
import { causalSoftmax, softmaxBackward } from "./CausalSoftmax";
import { Layer, requireCache } from "./Layer";
import { Linear } from "./Linear";
import { Parameter, prefixParameters } from "./Parameter";

type HeadCache = {
  query: Tensor;
  key: Tensor;
  value: Tensor;
  weights: Tensor;
};

export class CausalSelfAttention implements Layer {
  readonly queryProjection: Linear;
  readonly keyProjection: Linear;
  readonly valueProjection: Linear;
  readonly outputProjection: Linear;
  private readonly headSize: number;
  private readonly scale: number;
  private heads: HeadCache[] | null = null;

  constructor(
    private readonly dimension: number,
    private readonly headCount: number,
    random: SeededRandom,
    outputInitStd: number,
  ) {
    if (dimension % headCount !== 0) {
      throw new Error(`A dimensão ${dimension} precisa ser divisível pelo número de cabeças (${headCount}).`);
    }
    this.headSize = dimension / headCount;
    this.scale = 1 / Math.sqrt(this.headSize);
    this.queryProjection = new Linear(dimension, dimension, random);
    this.keyProjection = new Linear(dimension, dimension, random);
    this.valueProjection = new Linear(dimension, dimension, random);
    this.outputProjection = new Linear(dimension, dimension, random, outputInitStd);
  }

  forward(input: Tensor): Tensor {
    const queries = this.queryProjection.forward(input);
    const keys = this.keyProjection.forward(input);
    const values = this.valueProjection.forward(input);
    const combined = Tensor.zeros([input.rows, this.dimension]);
    const heads: HeadCache[] = [];

    for (let head = 0; head < this.headCount; head++) {
      const start = head * this.headSize;
      const end = start + this.headSize;
      const query = queries.sliceColumns(start, end);
      const key = keys.sliceColumns(start, end);
      const value = values.sliceColumns(start, end);
      const scores = query.matmulTransposed(key).scaleInPlace(this.scale);
      const weights = causalSoftmax(scores);
      combined.writeColumns(weights.matmul(value), start);
      heads.push({ query, key, value, weights });
    }

    this.heads = heads;
    return this.outputProjection.forward(combined);
  }

  backward(gradOutput: Tensor): Tensor {
    const heads = requireCache(this.heads, "CausalSelfAttention");
    const gradCombined = this.outputProjection.backward(gradOutput);
    const length = gradOutput.rows;
    const gradQueries = Tensor.zeros([length, this.dimension]);
    const gradKeys = Tensor.zeros([length, this.dimension]);
    const gradValues = Tensor.zeros([length, this.dimension]);

    heads.forEach(({ query, key, value, weights }, head) => {
      const start = head * this.headSize;
      const gradHeadOutput = gradCombined.sliceColumns(start, start + this.headSize);
      const gradWeights = gradHeadOutput.matmulTransposed(value);
      const gradScores = softmaxBackward(weights, gradWeights).scaleInPlace(this.scale);
      gradValues.writeColumns(weights.transposedMatmul(gradHeadOutput), start);
      gradQueries.writeColumns(gradScores.matmul(key), start);
      gradKeys.writeColumns(gradScores.transposedMatmul(query), start);
    });

    return this.queryProjection
      .backward(gradQueries)
      .addInPlace(this.keyProjection.backward(gradKeys))
      .addInPlace(this.valueProjection.backward(gradValues));
  }

  attentionWeights(): Tensor[] {
    return requireCache(this.heads, "CausalSelfAttention").map((head) => head.weights);
  }

  parameters(): Parameter[] {
    return [
      ...prefixParameters("query", this.queryProjection.parameters()),
      ...prefixParameters("key", this.keyProjection.parameters()),
      ...prefixParameters("value", this.valueProjection.parameters()),
      ...prefixParameters("output", this.outputProjection.parameters()),
    ];
  }
}
