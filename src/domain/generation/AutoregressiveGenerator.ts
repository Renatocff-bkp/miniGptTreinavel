import { TinyGPT } from "../model/TinyGPT";
import { SeededRandom } from "../random/SeededRandom";
import { nextTokenDistribution, SamplingOptions, sampleToken } from "./Sampler";

export type GenerationStep = {
  id: number;
  probability: number;
};

export type GenerationRequest = SamplingOptions & {
  promptIds: readonly number[];
  maxNewTokens: number;
  random: SeededRandom;
  shouldStop?: (generated: readonly GenerationStep[]) => boolean;
  onToken?: (step: GenerationStep) => void;
};

export function generateTokens(model: TinyGPT, request: GenerationRequest): GenerationStep[] {
  if (request.promptIds.length === 0) {
    throw new Error("A geração precisa de pelo menos um token no prompt.");
  }
  model.setTraining(false);
  const context = [...request.promptIds];
  const generated: GenerationStep[] = [];

  for (let index = 0; index < request.maxNewTokens; index++) {
    const window = context.slice(-model.config.contextSize);
    const logits = model.forward(window);
    const distribution = nextTokenDistribution(logits.row(logits.rows - 1), request);
    const id = sampleToken(distribution, request.random);
    const step = { id, probability: distribution.find((entry) => entry.id === id)!.probability };

    context.push(id);
    generated.push(step);
    request.onToken?.(step);
    if (request.shouldStop?.(generated)) break;
  }

  return generated;
}
