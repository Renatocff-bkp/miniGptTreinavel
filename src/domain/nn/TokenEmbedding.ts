import { SeededRandom } from "../random/SeededRandom";
import { Tensor } from "../tensor/Tensor";
import { requireCache } from "./Layer";
import { Parameter } from "./Parameter";

export class TokenEmbedding {
  readonly table: Parameter;
  private lastIds: readonly number[] | null = null;

  constructor(vocabSize: number, dimension: number, random: SeededRandom) {
    this.table = new Parameter(
      "table",
      Tensor.zeros([vocabSize, dimension]).map(() => random.normal(0, 0.02)),
    );
  }

  get vocabSize(): number {
    return this.table.value.rows;
  }

  forward(ids: readonly number[]): Tensor {
    const dimension = this.table.value.columns;
    const output = Tensor.zeros([ids.length, dimension]);
    ids.forEach((id, position) => {
      if (!Number.isInteger(id) || id < 0 || id >= this.vocabSize) {
        throw new Error(`O token ${id} está fora do vocabulário (0..${this.vocabSize - 1}).`);
      }
      output.data.set(this.table.value.row(id), position * dimension);
    });
    this.lastIds = ids;
    return output;
  }

  backward(gradOutput: Tensor): void {
    const ids = requireCache(this.lastIds, "TokenEmbedding");
    ids.forEach((id, position) => {
      const gradRow = this.table.grad.row(id);
      const incoming = gradOutput.row(position);
      for (let d = 0; d < gradRow.length; d++) gradRow[d]! += incoming[d]!;
    });
  }

  vectorOf(id: number): Float64Array {
    return this.table.value.row(id);
  }

  parameters(): Parameter[] {
    return [this.table];
  }
}
