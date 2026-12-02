export class Tensor {
  readonly data: Float64Array;
  readonly shape: readonly number[];

  constructor(data: Float64Array, shape: readonly number[]) {
    const expectedSize = shape.reduce((total, dimension) => total * dimension, 1);
    if (expectedSize !== data.length) {
      throw new Error(`O formato [${shape.join(", ")}] espera ${expectedSize} valores, recebidos ${data.length}.`);
    }
    this.data = data;
    this.shape = [...shape];
  }

  static zeros(shape: readonly number[]): Tensor {
    const size = shape.reduce((total, dimension) => total * dimension, 1);
    return new Tensor(new Float64Array(size), shape);
  }

  static fromRows(rows: readonly (readonly number[])[]): Tensor {
    const columns = rows[0]?.length ?? 0;
    const data = new Float64Array(rows.length * columns);
    rows.forEach((row, rowIndex) => {
      if (row.length !== columns) {
        throw new Error("Todas as linhas precisam ter o mesmo tamanho.");
      }
      data.set(row, rowIndex * columns);
    });
    return new Tensor(data, [rows.length, columns]);
  }

  static fromValues(values: readonly number[]): Tensor {
    return new Tensor(Float64Array.from(values), [values.length]);
  }

  get rank(): number {
    return this.shape.length;
  }

  get rows(): number {
    this.assertMatrix("rows");
    return this.shape[0]!;
  }

  get columns(): number {
    this.assertMatrix("columns");
    return this.shape[1]!;
  }

  get size(): number {
    return this.data.length;
  }

  get(row: number, column: number): number {
    return this.data[row * this.shape[1]! + column]!;
  }

  set(row: number, column: number, value: number): void {
    this.data[row * this.shape[1]! + column] = value;
  }

  row(index: number): Float64Array {
    const columns = this.columns;
    return this.data.subarray(index * columns, (index + 1) * columns);
  }

  clone(): Tensor {
    return new Tensor(new Float64Array(this.data), this.shape);
  }

  fill(value: number): this {
    this.data.fill(value);
    return this;
  }

  map(transform: (value: number, index: number) => number): Tensor {
    const result = new Float64Array(this.data.length);
    for (let index = 0; index < this.data.length; index++) {
      result[index] = transform(this.data[index]!, index);
    }
    return new Tensor(result, this.shape);
  }

  add(other: Tensor): Tensor {
    return this.clone().addInPlace(other);
  }

  addInPlace(other: Tensor): this {
    this.assertSameShape(other);
    for (let index = 0; index < this.data.length; index++) {
      this.data[index]! += other.data[index]!;
    }
    return this;
  }

  scale(factor: number): Tensor {
    return this.map((value) => value * factor);
  }

  scaleInPlace(factor: number): this {
    for (let index = 0; index < this.data.length; index++) {
      this.data[index]! *= factor;
    }
    return this;
  }

  matmul(other: Tensor): Tensor {
    const [m, n] = this.matrixShape();
    const [otherRows, p] = other.matrixShape();
    if (n !== otherRows) {
      throw new Error(`Não é possível multiplicar [${m}, ${n}] por [${otherRows}, ${p}].`);
    }
    const result = new Float64Array(m * p);
    const left = this.data;
    const right = other.data;
    for (let i = 0; i < m; i++) {
      const resultOffset = i * p;
      for (let k = 0; k < n; k++) {
        const factor = left[i * n + k]!;
        if (factor === 0) continue;
        const rightOffset = k * p;
        for (let j = 0; j < p; j++) {
          result[resultOffset + j]! += factor * right[rightOffset + j]!;
        }
      }
    }
    return new Tensor(result, [m, p]);
  }

  matmulTransposed(other: Tensor): Tensor {
    const [m, n] = this.matrixShape();
    const [p, otherColumns] = other.matrixShape();
    if (n !== otherColumns) {
      throw new Error(`Não é possível multiplicar [${m}, ${n}] pela transposta de [${p}, ${otherColumns}].`);
    }
    const result = new Float64Array(m * p);
    const left = this.data;
    const right = other.data;
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < p; j++) {
        let sum = 0;
        for (let k = 0; k < n; k++) {
          sum += left[i * n + k]! * right[j * n + k]!;
        }
        result[i * p + j] = sum;
      }
    }
    return new Tensor(result, [m, p]);
  }

  transposedMatmul(other: Tensor): Tensor {
    const [n, m] = this.matrixShape();
    const [otherRows, p] = other.matrixShape();
    if (n !== otherRows) {
      throw new Error(`Não é possível multiplicar a transposta de [${n}, ${m}] por [${otherRows}, ${p}].`);
    }
    const result = new Float64Array(m * p);
    const left = this.data;
    const right = other.data;
    for (let k = 0; k < n; k++) {
      for (let i = 0; i < m; i++) {
        const factor = left[k * m + i]!;
        if (factor === 0) continue;
        const resultOffset = i * p;
        const rightOffset = k * p;
        for (let j = 0; j < p; j++) {
          result[resultOffset + j]! += factor * right[rightOffset + j]!;
        }
      }
    }
    return new Tensor(result, [m, p]);
  }

  transpose(): Tensor {
    const [rows, columns] = this.matrixShape();
    const result = new Float64Array(rows * columns);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < columns; c++) {
        result[c * rows + r] = this.data[r * columns + c]!;
      }
    }
    return new Tensor(result, [columns, rows]);
  }

  sliceColumns(start: number, end: number): Tensor {
    const [rows, columns] = this.matrixShape();
    const width = end - start;
    const result = new Float64Array(rows * width);
    for (let r = 0; r < rows; r++) {
      result.set(this.data.subarray(r * columns + start, r * columns + end), r * width);
    }
    return new Tensor(result, [rows, width]);
  }

  writeColumns(source: Tensor, start: number): void {
    const [rows, columns] = this.matrixShape();
    const width = source.columns;
    for (let r = 0; r < rows; r++) {
      this.data.set(source.data.subarray(r * width, (r + 1) * width), r * columns + start);
    }
  }

  sumOfSquares(): number {
    let total = 0;
    for (const value of this.data) total += value * value;
    return total;
  }

  assertSameShape(other: Tensor): void {
    const sameShape = this.shape.length === other.shape.length && this.shape.every((dimension, index) => dimension === other.shape[index]);
    if (!sameShape) {
      throw new Error(`Formatos incompatíveis: [${this.shape.join(", ")}] e [${other.shape.join(", ")}].`);
    }
  }

  private matrixShape(): [number, number] {
    this.assertMatrix("matrix operation");
    return [this.shape[0]!, this.shape[1]!];
  }

  private assertMatrix(operation: string): void {
    if (this.rank !== 2) {
      throw new Error(`${operation} exige um tensor 2D, recebido rank ${this.rank}.`);
    }
  }
}
