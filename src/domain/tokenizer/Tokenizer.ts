export type TokenizerKind = "char" | "bpe";

export type CharTokenizerSnapshot = {
  kind: "char";
  alphabet: string[];
};

export type BpeTokenizerSnapshot = {
  kind: "bpe";
  alphabet: string[];
  merges: [string, string][];
};

export type TokenizerSnapshot = CharTokenizerSnapshot | BpeTokenizerSnapshot;

export interface Tokenizer {
  readonly kind: TokenizerKind;
  readonly vocabSize: number;
  encode(text: string): number[];
  decode(ids: readonly number[]): string;
  tokenText(id: number): string;
  unknownCharacters(text: string): string[];
  snapshot(): TokenizerSnapshot;
}

export class UnknownCharacterError extends Error {
  constructor(readonly characters: string[]) {
    super(`Caracteres fora do vocabulário: ${characters.map((character) => JSON.stringify(character)).join(", ")}.`);
  }
}

export function sortedAlphabet(text: string): string[] {
  return [...new Set(Array.from(text))].sort((a, b) => a.codePointAt(0)! - b.codePointAt(0)!);
}
