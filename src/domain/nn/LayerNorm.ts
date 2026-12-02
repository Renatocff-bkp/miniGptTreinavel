import { Tensor } from "../tensor/Tensor";
import { Layer, requireCache } from "./Layer";
import { Parameter } from "./Parameter";

const EPSILON = 1e-5;

export class LayerNorm implements Layer {
  readonly gain: Parameter;
  readonly shift: Parameter;
  private normalized: Tensor | null = null;
  private inverseStd: Float64Array | null = null;

  constructor(size: number) {
    this.gain = new Parameter("gain", Tensor.zeros([size]).fill(1));
    this.shift = new Parameter("shift", Tensor.zeros([size]));
  }

  forward(input: Tensor): Tensor {
    const { rows, columns } = input;
    const normalized = Tensor.zeros(input.shape);
    const inverseStd = new Float64Array(rows);
    const output = Tensor.zeros(input.shape);
    const gain = this.gain.value.data;
    const shift = this.shift.value.data;

    for (let r = 0; r < rows; r++) {
      const values = input.row(r);
      const mean = values.reduce((sum, value) => sum + value, 0) / columns;
      const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / columns;
      const invStd = 1 / Math.sqrt(variance + EPSILON);
      inverseStd[r] = invStd;
      for (let c = 0; c < columns; c++) {
        const xHat = (values[c]! - mean) * invStd;
        normalized.set(r, c, xHat);
        output.set(r, c, xHat * gain[c]! + shift[c]!);
      }
    }

    this.normalized = normalized;
    this.inverseStd = inverseStd;
    return output;
  }

  backward(gradOutput: Tensor): Tensor {
    const normalized = requireCache(this.normalized, "LayerNorm");
    const inverseStd = requireCache(this.inverseStd, "LayerNorm");
    const { rows, columns } = gradOutput;
    const gain = this.gain.value.data;
    const gradInput = Tensor.zeros(gradOutput.shape);

    for (let r = 0; r < rows; r++) {
      let sumGradXHat = 0;
      let sumGradXHatTimesXHat = 0;
      for (let c = 0; c < columns; c++) {
        const grad = gradOutput.get(r, c);
        const xHat = normalized.get(r, c);
        this.gain.grad.data[c]! += grad * xHat;
        this.shift.grad.data[c]! += grad;
        const gradXHat = grad * gain[c]!;
        sumGradXHat += gradXHat;
        sumGradXHatTimesXHat += gradXHat * xHat;
      }
      for (let c = 0; c < columns; c++) {
        const gradXHat = gradOutput.get(r, c) * gain[c]!;
        const xHat = normalized.get(r, c);
        const value = (inverseStd[r]! / columns) * (columns * gradXHat - sumGradXHat - xHat * sumGradXHatTimesXHat);
        gradInput.set(r, c, value);
      }
    }
    return gradInput;
  }

  parameters(): Parameter[] {
    return [this.gain, this.shift];
  }
}
