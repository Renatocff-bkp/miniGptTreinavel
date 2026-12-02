import { CharTokenizerSnapshot, sortedAlphabet, Tokenizer, UnknownCharacterError } from "./Tokenizer";

export class CharTokenizer implements Tokenizer {
  readonly kind = "char";
  private readonly idByCharacter: Map<string, number>;

  constructor(private readonly alphabet: readonly string[]) {
    this.idByCharacter = new Map(alphabet.map((character, id) => [character, id]));
    if (this.idByCharacter.size !== alphabet.length) {
      throw new Error("O alfabeto de caracteres contém duplicatas.");
    }
  }

  static train(text: string): CharTokenizer {
    return new CharTokenizer(sortedAlphabet(text));
  }

  static fromSnapshot(snapshot: CharTokenizerSnapshot): CharTokenizer {
    return new CharTokenizer(snapshot.alphabet);
  }

  get vocabSize(): number {
    return this.alphabet.length;
  }

  encode(text: string): number[] {
    const unknown = this.unknownCharacters(text);
    if (unknown.length > 0) throw new UnknownCharacterError(unknown);
    return Array.from(text, (character) => this.idByCharacter.get(character)!);
  }

  decode(ids: readonly number[]): string {
    return ids.map((id) => this.tokenText(id)).join("");
  }

  tokenText(id: number): string {
    const character = this.alphabet[id];
    if (character === undefined) throw new Error(`O token ${id} não existe no vocabulário.`);
    return character;
  }

  unknownCharacters(text: string): string[] {
    return [...new Set(Array.from(text).filter((character) => !this.idByCharacter.has(character)))];
  }

  snapshot(): CharTokenizerSnapshot {
    return { kind: "char", alphabet: [...this.alphabet] };
  }
}
