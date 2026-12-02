import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { splitCorpus, splitIntoParagraphs } from "../../src/application/data/CorpusSplitter";
import { normalizeText } from "../../src/application/data/TextNormalizer";
import { PrepareCorpus } from "../../src/application/use-cases/PrepareCorpus";
import { InMemoryCorpusRepository } from "../support/inMemory";

const paragraphs = Array.from({ length: 12 }, (_, index) => `parágrafo número ${index}.`);

describe("preparação do corpus", () => {
  it("normaliza aspas, travessões, espaços e quebras de linha", () => {
    const raw = "\u201cOl\u00e1\u201d \u2014  mundo\u2026\r\n\r\n\r\n\r\nfim\u00a0 ";
    assert.equal(normalizeText(raw), '"Olá" - mundo...\n\nfim');
  });

  it("separa parágrafos inteiros, sem sobreposição entre treino e validação", () => {
    const split = splitCorpus([{ name: "doc.txt", content: paragraphs.join("\n\n") }], 4);
    const train = splitIntoParagraphs(split.train);
    const validation = splitIntoParagraphs(split.validation);
    assert.equal(validation.length, 3);
    assert.equal(train.length, 9);
    assert.deepEqual(
      validation.filter((paragraph) => train.includes(paragraph)),
      [],
    );
  });

  it("é determinística", () => {
    const documents = [{ name: "doc.txt", content: paragraphs.join("\n\n") }];
    assert.deepEqual(splitCorpus(documents, 5), splitCorpus(documents, 5));
  });

  it("gera estatísticas e grava o resultado pelo repositório", () => {
    const repository = new InMemoryCorpusRepository({ train: "", validation: "" }, [{ name: "a.txt", content: paragraphs.join("\n\n") }]);
    const statistics = new PrepareCorpus(repository).execute(6);
    assert.equal(statistics.validationParagraphs, 2);
    assert.ok(repository.readProcessed().train.includes("parágrafo número 0."));
  });

  it("explica o erro quando não há documentos", () => {
    assert.throws(() => new PrepareCorpus(new InMemoryCorpusRepository({ train: "", validation: "" })).execute(10), /data\/raw/);
  });
});
