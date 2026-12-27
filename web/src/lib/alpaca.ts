// The book's Alpaca-style prompt (chapter 7). Mirrors llm/instruction.py
// `format_input` + `RESPONSE_HEADER`, which api/inference.instruct_prompt sends
// to the model: keep the two in step.

export const PREAMBLE =
  "Below is an instruction that describes a task. Write a response that appropriately completes the request.";
export const INSTRUCTION_HEADER = "\n\n### Instruction:\n";
export const INPUT_HEADER = "\n\n### Input:\n";
export const RESPONSE_HEADER = "\n\n### Response:\n";
export const END_OF_TEXT = "<|endoftext|>";

export type PromptPartKind = "template" | "instruction" | "input";

export interface PromptPart {
  kind: PromptPartKind;
  text: string;
}

/** The prompt as labelled parts; joined, they are exactly the text the model reads. */
export function promptParts(instruction: string, input: string): PromptPart[] {
  const parts: PromptPart[] = [
    { kind: "template", text: PREAMBLE + INSTRUCTION_HEADER },
    { kind: "instruction", text: instruction },
  ];
  // Python's `if entry.get("input")`: an empty input drops the whole section.
  if (input) parts.push({ kind: "template", text: INPUT_HEADER }, { kind: "input", text: input });
  parts.push({ kind: "template", text: RESPONSE_HEADER });
  return parts;
}

export function formatPrompt(instruction: string, input: string): string {
  return promptParts(instruction, input)
    .map((p) => p.text)
    .join("");
}
