import { SeededRandom } from "../../domain/random/SeededRandom";

export type TrainingWindow = {
  input: number[];
  target: number[];
};

export function randomWindow(ids: readonly number[], contextSize: number, random: SeededRandom): TrainingWindow {
  if (ids.length < 2) {
    throw new Error("Cada conjunto precisa de pelo menos dois tokens para formar uma janela de treino.");
  }
  const length = Math.min(contextSize, ids.length - 1);
  const start = random.integer(ids.length - length);
  return {
    input: ids.slice(start, start + length),
    target: ids.slice(start + 1, start + length + 1),
  };
}

export function randomWindows(ids: readonly number[], contextSize: number, count: number, random: SeededRandom): TrainingWindow[] {
  return Array.from({ length: count }, () => randomWindow(ids, contextSize, random));
}

export function consecutiveWindows(ids: readonly number[], contextSize: number): TrainingWindow[] {
  const windows: TrainingWindow[] = [];
  for (let start = 0; start < ids.length - 1; start += contextSize) {
    const end = Math.min(start + contextSize, ids.length - 1);
    windows.push({ input: ids.slice(start, end), target: ids.slice(start + 1, end + 1) });
  }
  return windows;
}
