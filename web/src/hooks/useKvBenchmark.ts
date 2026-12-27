import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError } from "../api/client";
import { type DoneEvent, streamEvents } from "../api/stream";

/** Fixed workload so results are comparable between runs: the book's prompt, greedy. */
export const BENCHMARK = {
  prompt: "Every effort moves you",
  max_new_tokens: 64,
  temperature: 0,
  top_k: null,
} as const;

export interface KvBenchmarkResult {
  cachedTps: number;
  uncachedTps: number;
  speedup: number;
  tokens: number;
  device: string;
  measuredAt: string;
}

export type BenchmarkPhase = "idle" | "warmup" | "cached" | "uncached" | "done" | "error";

const STORAGE_KEY = "kv-benchmark";

function load(device: string | null): KvBenchmarkResult | null {
  if (!device) return null;
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null") as KvBenchmarkResult | null;
    return saved && saved.device === device && saved.speedup > 0 ? saved : null;
  } catch {
    return null;
  }
}

async function timedRun(useCache: boolean, maxTokens: number, signal: AbortSignal): Promise<DoneEvent> {
  const out: { done: DoneEvent | null; failure: string | null } = { done: null, failure: null };
  await streamEvents(
    "/api/generate/stream",
    { ...BENCHMARK, max_new_tokens: maxTokens, use_kv_cache: useCache },
    (event) => {
      if (event.type === "done") out.done = event.data;
      else if (event.type === "error") out.failure = event.data.message;
    },
    signal,
  );
  if (out.failure) throw new ApiError(500, "generation_failed", out.failure);
  if (!out.done) throw new ApiError(0, "unreachable", "The benchmark stream ended unexpectedly");
  return out.done;
}

/**
 * Measure how much faster decoding is with the KV cache, on this server.
 *
 * Runs a short warm-up, then the same greedy generation with and without the
 * cache, and compares the server-reported tokens per second. The result is kept
 * per device in localStorage.
 */
export function useKvBenchmark(device: string | null) {
  const [result, setResult] = useState<KvBenchmarkResult | null>(() => load(device));
  const [phase, setPhase] = useState<BenchmarkPhase>("idle");
  const [error, setError] = useState<ApiError | null>(null);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => setResult(load(device)), [device]);
  useEffect(() => () => controller.current?.abort(), []);

  const measure = useCallback(async () => {
    if (!device) return;
    controller.current?.abort();
    const ctrl = new AbortController();
    controller.current = ctrl;
    setError(null);
    try {
      setPhase("warmup");
      await timedRun(true, 4, ctrl.signal);
      setPhase("cached");
      const cached = await timedRun(true, BENCHMARK.max_new_tokens, ctrl.signal);
      setPhase("uncached");
      const uncached = await timedRun(false, BENCHMARK.max_new_tokens, ctrl.signal);
      if (!cached.tokens_per_s || !uncached.tokens_per_s) {
        throw new ApiError(0, "client_error", "The server did not report a speed");
      }
      if (cached.tokens !== uncached.tokens) {
        // Greedy decoding is deterministic, so this means the outputs diverged.
        throw new ApiError(0, "client_error", "The two runs produced different lengths, so they can't be compared");
      }
      const measured: KvBenchmarkResult = {
        cachedTps: cached.tokens_per_s,
        uncachedTps: uncached.tokens_per_s,
        speedup: cached.tokens_per_s / uncached.tokens_per_s,
        tokens: cached.tokens,
        device,
        measuredAt: new Date().toISOString(),
      };
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(measured));
      } catch {
        // storage blocked: keep the result for this visit only
      }
      setResult(measured);
      setPhase("done");
    } catch (err) {
      if (ctrl.signal.aborted) {
        setPhase(result ? "done" : "idle");
        return;
      }
      setError(err instanceof ApiError ? err : new ApiError(0, "client_error", String(err)));
      setPhase("error");
    } finally {
      if (controller.current === ctrl) controller.current = null;
    }
  }, [device, result]);

  const cancel = useCallback(() => controller.current?.abort(), []);

  const running = phase === "warmup" || phase === "cached" || phase === "uncached";
  return { result, phase, running, error, measure, cancel };
}
