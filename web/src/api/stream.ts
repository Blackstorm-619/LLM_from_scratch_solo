import { send } from "./client";
import type { Candidate, FinishReason, ModelRole } from "./types";

// Server-Sent Events from /api/generate/stream and /api/instruct/stream.

export interface StartEvent {
  model: ModelRole;
  prompt_tokens: number;
  kv_cache: boolean;
}

export interface TokenEvent {
  id: number;
  token: string;
  /** Probability of this token under the sampling distribution (after temperature/top-k). */
  p: number;
  top5: Candidate[];
}

export interface DoneEvent {
  tokens: number;
  finish_reason: FinishReason;
  elapsed_ms: number;
  tokens_per_s: number | null;
}

export interface StreamErrorEvent {
  code: string;
  message: string;
}

export type StreamEvent =
  | { type: "start"; data: StartEvent }
  | { type: "token"; data: TokenEvent }
  | { type: "done"; data: DoneEvent }
  | { type: "error"; data: StreamErrorEvent };

const EVENT_TYPES = new Set(["start", "token", "done", "error"]);

function parseBlock(block: string): StreamEvent | null {
  let type = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) type = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  if (!EVENT_TYPES.has(type) || data.length === 0) return null;
  return { type, data: JSON.parse(data.join("\n")) } as StreamEvent;
}

/**
 * POST `body` to a streaming endpoint and call `onEvent` for each event, in order.
 * Resolves when the stream ends. Throws ApiError if the request is rejected
 * (validation, busy model, server down) and AbortError if `signal` aborts.
 */
export async function streamEvents(
  path: string,
  body: unknown,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const init: RequestInit = {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
  };
  if (signal) init.signal = signal;
  const response = await send(path, init);
  if (!response.body) throw new Error("Streaming is not supported by this browser");

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value.replace(/\r\n?/g, "\n");
      let end = buffer.indexOf("\n\n");
      while (end !== -1) {
        const event = parseBlock(buffer.slice(0, end));
        buffer = buffer.slice(end + 2);
        if (event) onEvent(event);
        end = buffer.indexOf("\n\n");
      }
    }
    const tail = buffer.trim() ? parseBlock(buffer) : null;
    if (tail) onEvent(tail);
  } catch (err) {
    // A bad event or a throwing handler: close the body so the server stops generating.
    await reader.cancel().catch(() => {});
    throw err;
  } finally {
    reader.releaseLock();
  }
}
