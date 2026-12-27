import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError } from "../api/client";
import { type DoneEvent, type StartEvent, type TokenEvent, streamEvents } from "../api/stream";

export type GenerationStatus = "idle" | "streaming" | "done" | "stopped" | "error";

export interface GenerationMetrics {
  tokens: number;
  elapsedMs: number;
  tokensPerS: number | null;
  /** True once the server's own timing (the `done` event) replaced the live estimate. */
  final: boolean;
}

export interface GenerationState {
  status: GenerationStatus;
  /** The prompt text this output continues. */
  prompt: string;
  start: StartEvent | null;
  tokens: TokenEvent[];
  done: DoneEvent | null;
  metrics: GenerationMetrics | null;
  error: ApiError | null;
}

const IDLE: GenerationState = {
  status: "idle",
  prompt: "",
  start: null,
  tokens: [],
  done: null,
  metrics: null,
  error: null,
};

const TICK_MS = 100;

function toApiError(err: unknown): ApiError {
  if (err instanceof ApiError) return err;
  return new ApiError(0, "client_error", err instanceof Error ? err.message : String(err));
}

/**
 * Run one streaming generation at a time against `path`.
 *
 * Live metrics are measured in the browser from the `start` event; when the
 * stream finishes they are replaced by the server's timing from `done`.
 */
export function useGeneration(path: string) {
  const [state, setState] = useState<GenerationState>(IDLE);
  const controller = useRef<AbortController | null>(null);
  const startedAt = useRef(0);
  const ticker = useRef<number | undefined>(undefined);

  const stopTicker = () => window.clearInterval(ticker.current);

  const live = (count: number): GenerationMetrics => {
    const elapsedMs = performance.now() - startedAt.current;
    return {
      tokens: count,
      elapsedMs,
      tokensPerS: elapsedMs > 0 && count > 0 ? (count / elapsedMs) * 1000 : null,
      final: false,
    };
  };

  /** Resolves to true if the run finished normally (a `done` event), false otherwise. */
  const run = useCallback(async (body: Record<string, unknown>, promptText: string): Promise<boolean> => {
    controller.current?.abort();
    stopTicker();
    const ctrl = new AbortController();
    controller.current = ctrl;
    setState({ ...IDLE, status: "streaming", prompt: promptText });
    let finished = false;

    try {
      await streamEvents(
        path,
        body,
        (event) => {
          if (ctrl.signal.aborted) return;
          switch (event.type) {
            case "start":
              startedAt.current = performance.now();
              ticker.current = window.setInterval(() => {
                setState((s) => (s.status === "streaming" ? { ...s, metrics: live(s.tokens.length) } : s));
              }, TICK_MS);
              setState((s) => ({ ...s, start: event.data, metrics: live(0) }));
              break;
            case "token":
              setState((s) => {
                const tokens = [...s.tokens, event.data];
                return { ...s, tokens, metrics: live(tokens.length) };
              });
              break;
            case "done":
              finished = true;
              stopTicker();
              setState((s) => ({
                ...s,
                status: "done",
                done: event.data,
                metrics: {
                  tokens: event.data.tokens,
                  elapsedMs: event.data.elapsed_ms,
                  tokensPerS: event.data.tokens_per_s,
                  final: true,
                },
              }));
              break;
            case "error":
              stopTicker();
              setState((s) => ({
                ...s,
                status: "error",
                // Failed after the response started: report it as a server error.
                error: new ApiError(500, event.data.code, event.data.message),
              }));
              break;
          }
        },
        ctrl.signal,
      );
      // A stream that ends without `done` or `error` was cut off (e.g. the server stopped).
      setState((s) =>
        s.status === "streaming" && !ctrl.signal.aborted
          ? { ...s, status: "error", error: new ApiError(0, "unreachable", "The stream ended unexpectedly") }
          : s,
      );
      return finished && !ctrl.signal.aborted;
    } catch (err) {
      if (!ctrl.signal.aborted) setState((s) => ({ ...s, status: "error", error: toApiError(err) }));
      return false;
    } finally {
      // A superseded run must not clear the ticker of the run that replaced it.
      if (controller.current === ctrl) stopTicker();
    }
  }, [path]);

  /** Stop the current generation; tokens received so far are kept. */
  const stop = useCallback(() => {
    if (!controller.current) return;
    controller.current.abort();
    controller.current = null;
    stopTicker();
    setState((s) => (s.status === "streaming" ? { ...s, status: "stopped" } : s));
  }, []);

  const reset = useCallback(() => {
    controller.current?.abort();
    controller.current = null;
    stopTicker();
    setState(IDLE);
  }, []);

  useEffect(() => () => {
    controller.current?.abort();
    stopTicker();
  }, []);

  return { state, run, stop, reset };
}
