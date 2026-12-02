import { SeededRandom } from "../random/SeededRandom";
import { Tensor } from "../tensor/Tensor";
import { Parameter } from "./Parameter";

export class PositionalEmbedding {
  readonly table: Parameter;
  private lastLength = 0;

  constructor(maxLength: number, dimension: number, random: SeededRandom) {
    this.table = new Parameter(
      "table",
      Tensor.zeros([maxLength, dimension]).map(() => random.normal(0, 0.02)),
    );
  }

  get maxLength(): number {
    return this.table.value.rows;
  }

  forward(length: number): Tensor {
    if (length > this.maxLength) {
      throw new Error(`Sequência de ${length} tokens excede a janela de contexto de ${this.maxLength}.`);
    }
    this.lastLength = length;
    const dimension = this.table.value.columns;
    return new Tensor(this.table.value.data.slice(0, length * dimension), [length, dimension]);
  }

  backward(gradOutput: Tensor): void {
    const dimension = this.table.value.columns;
    const grad = this.table.grad.data;
    for (let index = 0; index < this.lastLength * dimension; index++) {
      grad[index]! += gradOutput.data[index]!;
    }
  }

  parameters(): Parameter[] {
    return [this.table];
  }
}
