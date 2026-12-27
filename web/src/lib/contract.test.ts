// The TypeScript side of tests/test_web_contract.py: the fixture there is built
// from the Python code, so these tests fail if the frontend drifts from it.
import { describe, expect, it } from "vitest";

import contract from "../../../tests/fixtures/web_contract.json";
import { formatPrompt, promptParts } from "./alpaca";
import { BOOK_LOGITS, samplingDistribution } from "./sampling";

describe("Alpaca prompt (llm/instruction.py format_input + RESPONSE_HEADER)", () => {
  it.each(contract.instruct_prompts)("matches Python for %j", ({ instruction, input, prompt }) => {
    expect(formatPrompt(instruction, input)).toBe(prompt);
  });

  it("labels the user's text separately from the template", () => {
    const parts = promptParts("Do it.", "this");
    expect(parts.filter((p) => p.kind === "instruction").map((p) => p.text)).toEqual(["Do it."]);
    expect(parts.filter((p) => p.kind === "input").map((p) => p.text)).toEqual(["this"]);
    expect(promptParts("Do it.", "").some((p) => p.kind === "input")).toBe(false);
  });
});

describe("sampling preview (llm/generation.py _sample_next)", () => {
  it("uses the book's section 5.3.1 logits", () => {
    expect(BOOK_LOGITS).toEqual(contract.book_logits);
  });

  it.each(contract.sampling.filter((c) => c.temperature > 0))(
    "matches Python at temperature $temperature, top-k $top_k",
    ({ temperature, top_k, probs, argmax }) => {
      const got = samplingDistribution(BOOK_LOGITS, temperature, top_k);
      expect(got).toHaveLength(BOOK_LOGITS.length);
      got.forEach((p, i) => expect(p).toBeCloseTo(probs?.[i] ?? Number.NaN, 9));
      expect(got.indexOf(Math.max(...got))).toBe(argmax);
    },
  );

  it("puts all probability on Python's greedy pick at temperature 0", () => {
    const greedy = contract.sampling.find((c) => c.temperature === 0);
    expect(greedy?.chosen).toBeDefined();
    const got = samplingDistribution(BOOK_LOGITS, 0, null);
    expect(got[greedy?.chosen ?? -1]).toBe(1);
    expect(got.reduce((a, b) => a + b, 0)).toBe(1);
  });
});
