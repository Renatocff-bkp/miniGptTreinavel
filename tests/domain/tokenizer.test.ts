import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { BpeTokenizer } from "../../src/domain/tokenizer/BpeTokenizer";
import { CharTokenizer } from "../../src/domain/tokenizer/CharTokenizer";
import { restoreTokenizer } from "../../src/domain/tokenizer/TokenizerFactory";
import { UnknownCharacterError } from "../../src/domain/tokenizer/Tokenizer";

const TEXT = "a atenção ajuda a ação.\nação e atenção.";

describe("CharTokenizer", () => {
  const tokenizer = CharTokenizer.train(TEXT);

  it("cria um id por caractere distinto e faz ida e volta sem perdas", () => {
    assert.equal(tokenizer.vocabSize, new Set(Array.from(TEXT)).size);
    assert.equal(tokenizer.decode(tokenizer.encode(TEXT)), TEXT);
  });

  it("aponta caracteres desconhecidos em vez de inventar ids", () => {
    assert.deepEqual(tokenizer.unknownCharacters("açãoZ!"), ["Z", "!"]);
    assert.throws(() => tokenizer.encode("Z"), UnknownCharacterError);
  });

  it("restaura o mesmo vocabulário a partir do snapshot", () => {
    const restored = restoreTokenizer(tokenizer.snapshot());
    assert.deepEqual(restored.encode(TEXT), tokenizer.encode(TEXT));
  });
});

describe("BpeTokenizer", () => {
  const tokenizer = BpeTokenizer.train(TEXT.repeat(5), 40);

  it("aprende fusões que encurtam a sequência", () => {
    assert.ok(tokenizer.mergeCount > 0);
    assert.ok(tokenizer.encode(TEXT).length < Array.from(TEXT).length);
  });

  it("faz ida e volta sem perdas e é determinístico", () => {
    assert.equal(tokenizer.decode(tokenizer.encode(TEXT)), TEXT);
    assert.deepEqual(BpeTokenizer.train(TEXT.repeat(5), 40).snapshot(), tokenizer.snapshot());
  });

  it("restaura as mesmas fusões a partir do snapshot", () => {
    const restored = restoreTokenizer(tokenizer.snapshot());
    assert.equal(restored.vocabSize, tokenizer.vocabSize);
    assert.deepEqual(restored.encode(TEXT), tokenizer.encode(TEXT));
  });
});
