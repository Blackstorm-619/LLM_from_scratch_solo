import type {
  AttentionRequest,
  AttentionResponse,
  ClassifyResponse,
  ErrorBody,
  HealthResponse,
  InstructRequest,
  InstructResponse,
  LogitLensRequest,
  LogitLensResponse,
  ModelInfo,
  NeighborsRequest,
  NeighborsResponse,
  TokenizeResponse,
} from "./types";

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

/**
 * A failed API call. `status` is 0 when the server could not be reached at all.
 * `code` is the API's error code (e.g. "model_busy") or a client-side one.
 */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown[] | null;

  constructor(status: number, code: string, message: string, details: unknown[] | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }

  /** The API is down or the dev proxy could not reach it. */
  get unreachable(): boolean {
    return this.status === 0 || this.code === "unreachable";
  }
}

function isErrorBody(value: unknown): value is { error: ErrorBody } {
  if (typeof value !== "object" || value === null || !("error" in value)) return false;
  const error = (value as { error: unknown }).error;
  return typeof error === "object" && error !== null && "code" in error && "message" in error;
}

async function errorFrom(response: Response): Promise<ApiError> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    // Not JSON: typically the dev proxy answering because the API is not running.
  }
  if (isErrorBody(body)) {
    const { code, message, details } = body.error;
    return new ApiError(response.status, code, message, details ?? null);
  }
  if (response.status >= 500) {
    return new ApiError(response.status, "unreachable", "The API server is not responding");
  }
  return new ApiError(response.status, "http_error", `Request failed with status ${response.status}`);
}

/** Send a request to the API and return the raw response, or throw an ApiError. */
export async function send(path: string, init: RequestInit = {}): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(BASE + path, init);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "unreachable", "Could not connect to the API server");
  }
  if (!response.ok) throw await errorFrom(response);
  return response;
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await send(path, signal ? { signal } : {});
  return (await response.json()) as T;
}

async function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const init: RequestInit = {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  if (signal) init.signal = signal;
  const response = await send(path, init);
  return (await response.json()) as T;
}

export const api = {
  health: (signal?: AbortSignal) => getJson<HealthResponse>("/api/health", signal),
  models: (signal?: AbortSignal) => getJson<ModelInfo[]>("/api/models", signal),
  tokenize: (text: string, signal?: AbortSignal) =>
    postJson<TokenizeResponse>("/api/tokenize", { text }, signal),
  instruct: (req: InstructRequest, signal?: AbortSignal) =>
    postJson<InstructResponse>("/api/instruct", req, signal),
  classify: (text: string, signal?: AbortSignal) =>
    postJson<ClassifyResponse>("/api/classify", { text }, signal),
  attention: (req: AttentionRequest, signal?: AbortSignal) =>
    postJson<AttentionResponse>("/api/attention", req, signal),
  logitLens: (req: LogitLensRequest, signal?: AbortSignal) =>
    postJson<LogitLensResponse>("/api/logit-lens", req, signal),
  neighbors: (req: NeighborsRequest, signal?: AbortSignal) =>
    postJson<NeighborsResponse>("/api/embeddings/neighbors", req, signal),
};
