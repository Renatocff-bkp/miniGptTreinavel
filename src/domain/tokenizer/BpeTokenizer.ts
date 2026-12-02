import { BpeTokenizerSnapshot, sortedAlphabet, Tokenizer, UnknownCharacterError } from "./Tokenizer";

const CHUNK_PATTERN = /\s*\S+|\s+/gu;
const PAIR_SEPARATOR = "\u0000";

type Pair = [string, string];

export class BpeTokenizer implements Tokenizer {
  readonly kind = "bpe";
  private readonly vocabulary: string[];
  private readonly idByToken = new Map<string, number>();
  private readonly rankByPair = new Map<string, number>();
  private readonly alphabetSet: Set<string>;
  private readonly chunkCache = new Map<string, number[]>();

  constructor(
    private readonly alphabet: readonly string[],
    private readonly merges: readonly Pair[],
  ) {
    this.alphabetSet = new Set(alphabet);
    this.vocabulary = [];
    alphabet.forEach((character) => this.register(character));
    merges.forEach(([left, right], rank) => {
      this.rankByPair.set(pairKey(left, right), rank);
      this.register(left + right);
    });
  }

  static train(text: string, targetVocabSize: number, coverageText = ""): BpeTokenizer {
    const alphabet = sortedAlphabet(text + coverageText);
    const words = countChunks(text);
    const merges: Pair[] = [];
    const vocabulary = new Set(alphabet);

    while (vocabulary.size < targetVocabSize) {
      const best = mostFrequentPair(words);
      if (!best || best.count < 2) break;
      merges.push(best.pair);
      vocabulary.add(best.pair[0] + best.pair[1]);
      for (const word of words) word.symbols = mergePair(word.symbols, best.pair);
    }

    return new BpeTokenizer(alphabet, merges);
  }

  static fromSnapshot(snapshot: BpeTokenizerSnapshot): BpeTokenizer {
    return new BpeTokenizer(snapshot.alphabet, snapshot.merges);
  }

  get vocabSize(): number {
    return this.vocabulary.length;
  }

  get mergeCount(): number {
    return this.merges.length;
  }

  encode(text: string): number[] {
    const unknown = this.unknownCharacters(text);
    if (unknown.length > 0) throw new UnknownCharacterError(unknown);
    return (text.match(CHUNK_PATTERN) ?? []).flatMap((chunk) => this.encodeChunk(chunk));
  }

  decode(ids: readonly number[]): string {
    return ids.map((id) => this.tokenText(id)).join("");
  }

  tokenText(id: number): string {
    const token = this.vocabulary[id];
    if (token === undefined) throw new Error(`O token ${id} não existe no vocabulário.`);
    return token;
  }

  unknownCharacters(text: string): string[] {
    return [...new Set(Array.from(text).filter((character) => !this.alphabetSet.has(character)))];
  }

  snapshot(): BpeTokenizerSnapshot {
    return { kind: "bpe", alphabet: [...this.alphabet], merges: this.merges.map(([left, right]) => [left, right]) };
  }

  private encodeChunk(chunk: string): number[] {
    const cached = this.chunkCache.get(chunk);
    if (cached) return cached;

    let symbols = Array.from(chunk);
    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestPair: Pair | null = null;
      for (let index = 0; index < symbols.length - 1; index++) {
        const rank = this.rankByPair.get(pairKey(symbols[index]!, symbols[index + 1]!));
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPair = [symbols[index]!, symbols[index + 1]!];
        }
      }
      if (!bestPair) break;
      symbols = mergePair(symbols, bestPair);
    }

    const ids = symbols.map((symbol) => this.idByToken.get(symbol)!);
    this.chunkCache.set(chunk, ids);
    return ids;
  }

  private register(token: string): void {
    if (!this.idByToken.has(token)) {
      this.idByToken.set(token, this.vocabulary.length);
      this.vocabulary.push(token);
    }
  }
}

type WordEntry = { symbols: string[]; count: number };

function countChunks(text: string): WordEntry[] {
  const counts = new Map<string, number>();
  for (const chunk of text.match(CHUNK_PATTERN) ?? []) counts.set(chunk, (counts.get(chunk) ?? 0) + 1);
  return [...counts.entries()].map(([chunk, count]) => ({ symbols: Array.from(chunk), count }));
}

function mostFrequentPair(words: readonly WordEntry[]): { pair: Pair; count: number } | null {
  const counts = new Map<string, number>();
  for (const { symbols, count } of words) {
    for (let index = 0; index < symbols.length - 1; index++) {
      const key = pairKey(symbols[index]!, symbols[index + 1]!);
      counts.set(key, (counts.get(key) ?? 0) + count);
    }
  }
  let bestKey: string | null = null;
  let bestCount = 0;
  for (const [key, count] of counts) {
    if (count > bestCount || (count === bestCount && bestKey !== null && key < bestKey)) {
      bestKey = key;
      bestCount = count;
    }
  }
  if (bestKey === null) return null;
  const [left, right] = bestKey.split(PAIR_SEPARATOR) as Pair;
  return { pair: [left, right], count: bestCount };
}

function mergePair(symbols: readonly string[], [left, right]: Pair): string[] {
  const merged: string[] = [];
  for (let index = 0; index < symbols.length; index++) {
    if (index < symbols.length - 1 && symbols[index] === left && symbols[index + 1] === right) {
      merged.push(left + right);
      index++;
    } else {
      merged.push(symbols[index]!);
    }
  }
  return merged;
}

function pairKey(left: string, right: string): string {
  return left + PAIR_SEPARATOR + right;
}
