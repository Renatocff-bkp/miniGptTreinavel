import { generateTokens } from "../../domain/generation/AutoregressiveGenerator";
import { SeededRandom } from "../../domain/random/SeededRandom";
import { LoadedModel } from "../model/ModelCheckpoint";

export type GenerationSettings = {
  prompt: string;
  maxNewTokens: number;
  temperature: number;
  topK: number;
  seed: number;
  stopSequence?: string;
};

export type GeneratedToken = {
  text: string;
  probability: number;
};

export type GenerationResult = {
  prompt: string;
  completion: string;
  removedCharacters: string[];
  tokens: GeneratedToken[];
  averageProbability: number;
  promptWasTruncated: boolean;
};

export class GenerateText {
  constructor(private readonly loaded: LoadedModel) {}

  execute(settings: GenerationSettings, onText?: (text: string) => void): GenerationResult {
    const { model, tokenizer } = this.loaded;
    const removedCharacters = tokenizer.unknownCharacters(settings.prompt);
    const cleanPrompt = Array.from(settings.prompt)
      .filter((character) => !removedCharacters.includes(character))
      .join("");
    const promptIds = cleanPrompt.length > 0 ? tokenizer.encode(cleanPrompt) : this.fallbackPrompt();
    const tokens: GeneratedToken[] = [];
    const stopSequence = settings.stopSequence ?? "";
    let completion = "";
    let stopped = false;

    generateTokens(model, {
      promptIds,
      maxNewTokens: settings.maxNewTokens,
      temperature: settings.temperature,
      topK: settings.topK,
      random: new SeededRandom(settings.seed),
      onToken: (step) => {
        const text = tokenizer.tokenText(step.id);
        const searchFrom = Math.max(0, completion.length - stopSequence.length + 1);
        const extended = completion + text;
        const stopIndex = stopSequence.length > 0 ? extended.indexOf(stopSequence, searchFrom) : -1;
        stopped = stopIndex >= 0;
        const visible = stopped ? extended.slice(completion.length, Math.max(completion.length, stopIndex)) : text;
        tokens.push({ text, probability: step.probability });
        completion = stopped ? extended.slice(0, stopIndex) : extended;
        onText?.(visible);
      },
      shouldStop: () => stopped,
    });

    return {
      prompt: cleanPrompt,
      completion,
      removedCharacters,
      tokens,
      averageProbability: tokens.reduce((sum, token) => sum + token.probability, 0) / Math.max(1, tokens.length),
      promptWasTruncated: promptIds.length > model.config.contextSize,
    };
  }

  private fallbackPrompt(): number[] {
    const { tokenizer } = this.loaded;
    return tokenizer.unknownCharacters("\n").length === 0 ? tokenizer.encode("\n") : [0];
  }
}
