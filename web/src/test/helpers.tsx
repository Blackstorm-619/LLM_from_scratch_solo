import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { vi } from "vitest";

import type { ModelInfo, ModelRole } from "../api/types";
import { HealthContext, type HealthState } from "../hooks/useHealth";

const META: Record<ModelRole, Record<string, unknown>> = {
  base: { source: "openai-community/gpt2" },
  instruct: { eval: { ollama_score: 50.27, judge: "qwen2.5:7b-instruct" } },
  classifier: { metrics: { test_accuracy: 0.9566666666666667 } },
};

export function modelInfo(role: ModelRole, loaded = true): ModelInfo {
  return {
    name: role,
    display_name: role,
    kind: role,
    loaded,
    parameters: 124_000_000,
    context_length: 1024,
    error: loaded ? null : "missing checkpoint",
    metadata: META[role],
  };
}

/** The API is up with every model loaded, unless overridden. */
export function healthUp(overrides: Partial<HealthState> = {}): HealthState {
  const roles: ModelRole[] = ["base", "instruct", "classifier"];
  return {
    phase: "up",
    health: { status: "ok", models_loaded: roles, device: "cpu" },
    models: roles.map((r) => modelInfo(r)),
    error: null,
    checking: false,
    retry: () => {},
    ...overrides,
  };
}

export function renderWithHealth(ui: ReactElement, health: HealthState = healthUp()) {
  return render(<HealthContext.Provider value={health}>{ui}</HealthContext.Provider>);
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

/** An SSE body made of `events`, delivered in chunks of `chunkSize` bytes (to split events). */
export function sseResponse(events: { event: string; data: unknown }[], chunkSize = 7): Response {
  const text = events.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`).join("");
  const bytes = new TextEncoder().encode(text);
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < bytes.length; i += chunkSize) controller.enqueue(bytes.slice(i, i + chunkSize));
      controller.close();
    },
  });
  return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
}

/** Events for a generation that writes `pieces` and stops for `finish`. */
export function generationEvents(pieces: string[], finish: "eos" | "length", model: ModelRole = "instruct") {
  return [
    { event: "start", data: { model, prompt_tokens: 51, kv_cache: true } },
    ...pieces.map((token, i) => ({
      event: "token",
      data: { id: 1000 + i, token, p: 0.9, top5: [{ id: 1000 + i, piece: token, p: 0.9 }] },
    })),
    { event: "done", data: { tokens: pieces.length, finish_reason: finish, elapsed_ms: 120, tokens_per_s: 41.7 } },
  ];
}

/** Replace fetch with a handler keyed on the request path; returns the mock for call checks. */
export function mockFetch(handler: (path: string, body: unknown) => Response | Promise<Response>) {
  const mock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = typeof input === "string" ? input : new URL(input instanceof URL ? input.href : input.url).pathname;
    const body = typeof init?.body === "string" ? (JSON.parse(init.body) as unknown) : null;
    return handler(path, body);
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}
