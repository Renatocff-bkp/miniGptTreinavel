import { softmax } from "../loss/CrossEntropy";
import { SeededRandom } from "../random/SeededRandom";

export type SamplingOptions = {
  temperature: number;
  topK: number;
};

export type TokenProbability = {
  id: number;
  probability: number;
};

export function nextTokenDistribution(logits: ArrayLike<number>, options: SamplingOptions): TokenProbability[] {
  if (options.temperature < 0) {
    throw new Error(`A temperatura precisa ser >= 0, recebido ${options.temperature}.`);
  }
  if (options.temperature === 0) {
    return [{ id: argmax(logits), probability: 1 }];
  }

  const scaled = Array.from(logits, (value) => value / options.temperature);
  const ranked = softmax(scaled)
    .map((probability, id) => ({ id, probability }))
    .sort((a, b) => b.probability - a.probability);
  const kept = options.topK > 0 ? ranked.slice(0, options.topK) : ranked;
  const total = kept.reduce((sum, entry) => sum + entry.probability, 0);
  return kept.map((entry) => ({ id: entry.id, probability: entry.probability / total }));
}

export function sampleToken(distribution: readonly TokenProbability[], random: SeededRandom): number {
  const threshold = random.next();
  let cumulative = 0;
  for (const entry of distribution) {
    cumulative += entry.probability;
    if (threshold < cumulative) return entry.id;
  }
  return distribution[distribution.length - 1]!.id;
}

export function argmax(values: ArrayLike<number>): number {
  let best = 0;
  for (let index = 1; index < values.length; index++) {
    if (values[index]! > values[best]!) best = index;
  }
  return best;
}
