import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { nextTokenDistribution, sampleToken } from "../../src/domain/generation/Sampler";
import { SeededRandom } from "../../src/domain/random/SeededRandom";

const LOGITS = [1, 3, 2, 0.5];

describe("amostragem do próximo token", () => {
  it("temperatura 0 escolhe sempre o token mais provável", () => {
    assert.deepEqual(nextTokenDistribution(LOGITS, { temperature: 0, topK: 0 }), [{ id: 1, probability: 1 }]);
  });

  it("top-k mantém só os k candidatos mais prováveis e renormaliza", () => {
    const distribution = nextTokenDistribution(LOGITS, { temperature: 1, topK: 2 });
    assert.deepEqual(
      distribution.map((entry) => entry.id),
      [1, 2],
    );
    assert.ok(Math.abs(distribution.reduce((sum, entry) => sum + entry.probability, 0) - 1) < 1e-12);
  });

  it("temperatura alta achata a distribuição", () => {
    const cold = nextTokenDistribution(LOGITS, { temperature: 0.5, topK: 0 })[0]!.probability;
    const hot = nextTokenDistribution(LOGITS, { temperature: 2, topK: 0 })[0]!.probability;
    assert.ok(hot < cold);
  });

  it("o sorteio é reprodutível com a mesma semente", () => {
    const distribution = nextTokenDistribution(LOGITS, { temperature: 1, topK: 0 });
    const draw = (seed: number) => {
      const random = new SeededRandom(seed);
      return Array.from({ length: 20 }, () => sampleToken(distribution, random));
    };
    assert.deepEqual(draw(5), draw(5));
  });
});
