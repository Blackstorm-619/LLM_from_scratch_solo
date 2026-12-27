import { describe, expect, it } from "vitest";

import { matchesBook, PRESETS } from "../tabs/playgroundPresets";
import { formatPercent, samplingDistribution, visiblePiece } from "./sampling";

describe("samplingDistribution", () => {
  it("keeps ties with the k-th score, like the book's `logits < min_val` mask", () => {
    const got = samplingDistribution([3, 1, 3, 2], 1, 1);
    expect(got[0]).toBeCloseTo(0.5);
    expect(got[2]).toBeCloseTo(0.5);
    expect(got[1]).toBe(0);
    expect(got[3]).toBe(0);
  });

  it("treats top-k at or above the vocabulary size as no cut", () => {
    expect(samplingDistribution([1, 2], 1, 5)).toEqual(samplingDistribution([1, 2], 1, null));
  });
});

describe("token display", () => {
  it("makes whitespace visible", () => {
    expect(visiblePiece(" the\n\t")).toBe("␣the↵⇥");
    expect(visiblePiece("")).toBe("∅");
  });

  it("formats probabilities without claiming false precision", () => {
    expect(formatPercent(0.999)).toBe("100%");
    expect(formatPercent(0.4931)).toBe("49%");
    expect(formatPercent(0.0371)).toBe("3.7%");
    expect(formatPercent(0.0004)).toBe("<0.1%");
    expect(formatPercent(0)).toBe("0%");
  });
});

describe("book presets", () => {
  const book = PRESETS.find((p) => p.expected !== undefined);

  it("uses the settings printed in section 5.5", () => {
    expect(book?.prompt).toBe("Every effort moves you");
    expect(book?.settings).toMatchObject({ temperature: 1.5, topK: 50, seed: 123, maxNewTokens: 25 });
  });

  it("matches the book's text, ignoring trailing whitespace only", () => {
    if (!book?.expected) throw new Error("book preset missing");
    expect(matchesBook(book, `${book.expected}\n`)).toBe(true);
    expect(matchesBook(book, ` ${book.expected}`)).toBe(false);
    expect(matchesBook(book, book.expected.slice(0, -1))).toBe(false);
  });
});
