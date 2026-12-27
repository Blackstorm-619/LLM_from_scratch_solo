import type { ModelInfo } from "../api/types";

export interface Spec {
  label: string;
  value: string;
  /** Longer explanation, shown as a tooltip. */
  note?: string;
  /** A short explanation shown under the row, for facts that would otherwise look wrong. */
  detail?: string;
}

const VOCAB_SIZE = 50257;
/** Embedding width of each GPT-2 size (the model_configs of book section 5.5). */
const EMB_DIM: Record<string, number> = { "124M": 768, "355M": 1024, "774M": 1280, "1558M": 1600 };

/**
 * Parameters of the separate output layer, if this model keeps one. The book
 * doesn't tie the output layer to the token embedding, so a "124M" model
 * stores 163.0M: the extra is one more vocab x emb_dim matrix.
 */
export function untiedHeadParameters(model: ModelInfo): number | null {
  if (model.kind === "classifier" || model.parameters === null) return null;
  const size = /\b(\d+M)\b/.exec(model.display_name)?.[1];
  const dim = size ? EMB_DIM[size] : undefined;
  return dim ? VOCAB_SIZE * dim : null;
}

function at(meta: unknown, ...path: string[]): unknown {
  let value = meta;
  for (const key of path) {
    if (typeof value !== "object" || value === null) return undefined;
    value = (value as Record<string, unknown>)[key];
  }
  return value;
}

function num(meta: unknown, ...path: string[]): number | undefined {
  const value = at(meta, ...path);
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function str(meta: unknown, ...path: string[]): string | undefined {
  const value = at(meta, ...path);
  return typeof value === "string" ? value : undefined;
}

export function formatCount(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

/** "GPT-2 124M (pretrained, OpenAI weights)" -> ["GPT-2 124M", "pretrained, OpenAI weights"] */
export function splitDisplayName(name: string): [string, string | null] {
  const match = /^(.*?)\s*\((.*)\)$/.exec(name);
  return match ? [match[1] ?? name, match[2] ?? null] : [name, null];
}

/** The few facts worth showing about a loaded model, from /api/models. */
export function modelSpecs(model: ModelInfo, device: string | null): Spec[] {
  const specs: Spec[] = [];
  if (model.parameters !== null) {
    const spec: Spec = { label: "Parameters", value: formatCount(model.parameters) };
    const head = untiedHeadParameters(model);
    if (head !== null) {
      spec.detail = `${formatCount(model.parameters - head)} + ${formatCount(head)} for an output layer kept separate from the token embedding, as in the book.`;
    }
    specs.push(spec);
  }
  if (model.context_length !== null) {
    specs.push({ label: "Context", value: `${model.context_length.toLocaleString("en-US")} tokens` });
  }
  if (device) specs.push({ label: "Device", value: device.toUpperCase() });

  const score = num(model.metadata, "eval", "ollama_score");
  if (score !== undefined) {
    const judge = str(model.metadata, "eval", "judge");
    const reference = str(model.metadata, "eval", "reference");
    const scored = num(model.metadata, "eval", "scored");
    const spec: Spec = { label: "Judge score", value: `${score.toFixed(2)} / 100` };
    const note = [
      judge && `Scored by ${judge}${scored ? ` over ${scored} test responses` : ""}.`,
      reference,
    ].filter(Boolean);
    if (note.length) spec.note = note.join(" ");
    specs.push(spec);
  }
  const testAcc = num(model.metadata, "metrics", "test_accuracy");
  if (testAcc !== undefined) {
    specs.push({
      label: "Test accuracy",
      value: `${(testAcc * 100).toFixed(2)}%`,
      note: "Held-out SMS Spam Collection test split, as in the book (chapter 6).",
    });
  }
  return specs;
}
