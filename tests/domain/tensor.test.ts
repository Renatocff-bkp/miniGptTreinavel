import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { Tensor } from "../../src/domain/tensor/Tensor";

describe("Tensor", () => {
  const a = Tensor.fromRows([
    [1, 2, 3],
    [4, 5, 6],
  ]);
  const b = Tensor.fromRows([
    [7, 8],
    [9, 10],
    [11, 12],
  ]);

  it("multiplica matrizes", () => {
    assert.deepEqual(Array.from(a.matmul(b).data), [58, 64, 139, 154]);
  });

  it("multiplica pela transposta sem materializar a transposta", () => {
    assert.deepEqual(Array.from(a.matmulTransposed(b.transpose()).data), Array.from(a.matmul(b).data));
    assert.deepEqual(Array.from(a.transpose().transposedMatmul(b).data), Array.from(a.matmul(b).data));
  });

  it("recorta e escreve colunas", () => {
    const columns = a.sliceColumns(1, 3);
    assert.deepEqual(columns.shape, [2, 2]);
    assert.deepEqual(Array.from(columns.data), [2, 3, 5, 6]);
    const target = Tensor.zeros([2, 3]);
    target.writeColumns(columns, 1);
    assert.deepEqual(Array.from(target.data), [0, 2, 3, 0, 5, 6]);
  });

  it("rejeita formatos incompatíveis", () => {
    assert.throws(() => a.matmul(a), /Não é possível multiplicar/);
    assert.throws(() => a.add(b), /Formatos incompatíveis/);
    assert.throws(() => new Tensor(new Float64Array(3), [2, 2]), /espera 4 valores/);
  });
});
