import { BpeTokenizer } from "./BpeTokenizer";
import { CharTokenizer } from "./CharTokenizer";
import { Tokenizer, TokenizerKind, TokenizerSnapshot } from "./Tokenizer";

export type TokenizerTrainingOptions = {
  kind: TokenizerKind;
  bpeVocabSize: number;
};

export function trainTokenizer(trainingText: string, options: TokenizerTrainingOptions, coverageText = ""): Tokenizer {
  return options.kind === "bpe"
    ? BpeTokenizer.train(trainingText, options.bpeVocabSize, coverageText)
    : CharTokenizer.train(trainingText + coverageText);
}

export function restoreTokenizer(snapshot: TokenizerSnapshot): Tokenizer {
  return snapshot.kind === "bpe" ? BpeTokenizer.fromSnapshot(snapshot) : CharTokenizer.fromSnapshot(snapshot);
}

export function isTokenizerKind(value: string): value is TokenizerKind {
  return value === "char" || value === "bpe";
}
