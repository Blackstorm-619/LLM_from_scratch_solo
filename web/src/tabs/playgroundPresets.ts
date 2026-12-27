export interface SamplingSettings {
  temperature: number;
  /** null: no top-k filtering. */
  topK: number | null;
  maxNewTokens: number;
  /** null: a different random draw each run. */
  seed: number | null;
}

export interface Preset {
  id: string;
  label: string;
  prompt: string;
  settings: SamplingSettings;
  /** Where the example comes from. */
  source: string;
  /** The continuation the book prints for exactly these settings, if it prints one. */
  expected?: string;
}

export const PRESETS: readonly Preset[] = [
  {
    id: "book-5-5",
    label: "Every effort moves you",
    prompt: "Every effort moves you",
    settings: { temperature: 1.5, topK: 50, maxNewTokens: 25, seed: 123 },
    source: "Section 5.5: GPT-2 124M with OpenAI weights, seed 123, top-k 50, temperature 1.5",
    expected:
      " toward finding an ideal new way to practice something!\n\nWhat makes us want to be on top of that?",
  },
  {
    id: "greedy",
    label: "Same prompt, greedy",
    prompt: "Every effort moves you",
    settings: { temperature: 0, topK: null, maxNewTokens: 25, seed: null },
    source: "Greedy decoding always picks the most likely token, so every run is identical",
  },
  {
    id: "hello",
    label: "Hello, I am",
    prompt: "Hello, I am",
    settings: { temperature: 0, topK: null, maxNewTokens: 25, seed: null },
    source: "Section 4.7's prompt, which the untrained model turned into gibberish, now with trained weights",
  },
];

export const DEFAULT_SETTINGS: SamplingSettings = { temperature: 0.8, topK: 40, maxNewTokens: 50, seed: null };

export function sameSettings(a: SamplingSettings, b: SamplingSettings): boolean {
  return a.temperature === b.temperature && a.topK === b.topK && a.maxNewTokens === b.maxNewTokens && a.seed === b.seed;
}

/** The output matches the book if the continuation is the printed one (trailing whitespace aside). */
export function matchesBook(preset: Preset, continuation: string): boolean {
  return preset.expected !== undefined && continuation.trimEnd() === preset.expected;
}
