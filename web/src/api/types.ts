// Mirrors api/schemas.py. Keep the two in step when the API changes.

export type ModelRole = "base" | "instruct" | "classifier";
export type FinishReason = "eos" | "length";

export interface ErrorBody {
  code: string;
  message: string;
  details: unknown[] | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  models_loaded: ModelRole[];
  device: string;
}

export interface ModelInfo {
  name: ModelRole;
  display_name: string;
  kind: ModelRole;
  loaded: boolean;
  parameters: number | null;
  context_length: number | null;
  error: string | null;
  metadata: Record<string, unknown>;
}

export interface TokenOut {
  id: number;
  piece: string;
}

export interface TokenizeResponse {
  tokens: TokenOut[];
  count: number;
}

export interface SamplingParams {
  temperature?: number;
  top_k?: number | null;
  seed?: number | null;
}

export interface GenerateRequest extends SamplingParams {
  prompt: string;
  max_new_tokens?: number;
  use_kv_cache?: boolean;
}

export interface InstructRequest extends SamplingParams {
  instruction: string;
  input?: string;
  max_new_tokens?: number;
}

export interface InstructResponse {
  response: string;
  prompt: string;
  tokens: number;
  finish_reason: FinishReason;
  elapsed_ms: number;
}

export interface ClassifyResponse {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
}

/** Text to inspect: exactly one of `prompt` or `token_ids`. */
export type InspectInput = { prompt: string; token_ids?: never } | { token_ids: number[]; prompt?: never };

export type AttentionRequest = InspectInput & { layer?: number; head?: number };

export interface AttentionResponse {
  tokens: TokenOut[];
  layer: number;
  head: number | null;
  num_layers: number;
  num_heads: number;
  /** weights[i][j]: attention from token i to token j (0 for j > i). */
  weights: number[][];
}

export type LogitLensRequest = InspectInput & { layers?: number[]; top_n?: number };

export interface Candidate {
  id: number;
  piece: string;
  p: number;
}

export interface LensPosition {
  position: number;
  token: TokenOut;
  layers: { layer: number; top: Candidate[] }[];
}

export interface LogitLensResponse {
  layers: number[];
  num_layers: number;
  positions: LensPosition[];
}

export type NeighborsRequest = ({ token_id: number; text?: never } | { text: string; token_id?: never }) & {
  k?: number;
};

export interface NeighborsResponse {
  token: TokenOut;
  neighbors: { id: number; piece: string; similarity: number }[];
}
