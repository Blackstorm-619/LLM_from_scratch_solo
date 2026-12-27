import { describe, expect, it, vi } from "vitest";

import { generationEvents, jsonResponse, mockFetch, sseResponse } from "../test/helpers";
import { ApiError, send } from "./client";
import { type StreamEvent, streamEvents } from "./stream";

describe("send", () => {
  it("reports a refused connection as unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const err = await send("/api/health").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(0);
    expect((err as ApiError).unreachable).toBe(true);
  });

  it("keeps the API's own error code and message", async () => {
    mockFetch(() => jsonResponse({ error: { code: "model_busy", message: "busy", details: null } }, 503));
    const err = (await send("/api/classify").catch((e: unknown) => e)) as ApiError;
    expect([err.status, err.code, err.message]).toEqual([503, "model_busy", "busy"]);
    expect(err.unreachable).toBe(false);
  });

  it("treats a non-JSON 5xx (the dev proxy with no API behind it) as unreachable", async () => {
    mockFetch(() => new Response("Bad Gateway", { status: 502 }));
    const err = (await send("/api/health").catch((e: unknown) => e)) as ApiError;
    expect(err.code).toBe("unreachable");
  });

  it("reports other non-JSON failures by status", async () => {
    mockFetch(() => new Response("nope", { status: 404 }));
    const err = (await send("/api/nope").catch((e: unknown) => e)) as ApiError;
    expect([err.status, err.code]).toEqual([404, "http_error"]);
  });

  it("lets an abort through unchanged", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new DOMException("stop", "AbortError")));
    await expect(send("/api/health")).rejects.toMatchObject({ name: "AbortError" });
  });
});

describe("streamEvents", () => {
  const collect = async (response: Response) => {
    mockFetch(() => response);
    const events: StreamEvent[] = [];
    await streamEvents("/api/generate/stream", {}, (e) => events.push(e));
    return events;
  };

  it("parses events split across chunks, in order", async () => {
    const events = await collect(sseResponse(generationEvents(["The", " car"], "eos"), 3));
    expect(events.map((e) => e.type)).toEqual(["start", "token", "token", "done"]);
    expect(events[2]).toMatchObject({ type: "token", data: { token: " car" } });
  });

  it("handles CRLF line endings, comments, unknown events and a final event without a blank line", async () => {
    const body =
      ": keep-alive\r\n\r\n" +
      'event: ping\r\ndata: {}\r\n\r\n' +
      'event: token\r\ndata: {"id":1,"token":"a","p":1,"top5":[]}\r\n\r\n' +
      'event: done\ndata: {"tokens":1,"finish_reason":"eos","elapsed_ms":1,"tokens_per_s":null}';
    const events = await collect(new Response(body));
    expect(events.map((e) => e.type)).toEqual(["token", "done"]);
  });

  it("passes an error event through for the caller to show", async () => {
    const events = await collect(
      sseResponse([{ event: "error", data: { code: "generation_failed", message: "Generation failed" } }]),
    );
    expect(events).toEqual([{ type: "error", data: { code: "generation_failed", message: "Generation failed" } }]);
  });

  it("rejects with ApiError when the request itself is refused", async () => {
    mockFetch(() => jsonResponse({ error: { code: "prompt_too_long", message: "too long", details: null } }, 422));
    await expect(streamEvents("/api/generate/stream", {}, () => {})).rejects.toMatchObject({
      code: "prompt_too_long",
    });
  });

  it("cancels the body when a handler throws, so the server stops generating", async () => {
    const cancelled = vi.fn();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const text = generationEvents(["x"], "eos")
          .map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`)
          .join("");
        controller.enqueue(new TextEncoder().encode(text.slice(0, text.indexOf("event: token"))));
        // Stays open: a real stream would keep going.
      },
      cancel: cancelled,
    });
    mockFetch(() => new Response(stream));
    const boom = new Error("handler failed");
    await expect(
      streamEvents("/api/generate/stream", {}, () => {
        throw boom;
      }),
    ).rejects.toBe(boom);
    // The cancel travels through the decoder stream; don't depend on its timing.
    await vi.waitFor(() => expect(cancelled).toHaveBeenCalled());
  });

  it("decodes characters split across chunks (one byte at a time)", async () => {
    const events = await collect(sseResponse(generationEvents(["café", " 😀"], "eos"), 1));
    expect(events.filter((e) => e.type === "token").map((e) => (e.data as { token: string }).token)).toEqual([
      "café",
      " 😀",
    ]);
  });

  it("rejects with AbortError when stopped mid-stream, after the events so far", async () => {
    const ctrl = new AbortController();
    const first = generationEvents(["x"], "eos").slice(0, 2); // start + one token
    const text = first.map((e) => `event: ${e.event}\ndata: ${JSON.stringify(e.data)}\n\n`).join("");
    // Like a real fetch: aborting the request errors its body stream.
    mockFetch(() => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new TextEncoder().encode(text));
          ctrl.signal.addEventListener("abort", () => controller.error(new DOMException("stop", "AbortError")));
        },
      });
      return new Response(stream);
    });
    const seen: string[] = [];
    await expect(
      streamEvents(
        "/api/generate/stream",
        {},
        (e) => {
          seen.push(e.type);
          if (e.type === "token") ctrl.abort();
        },
        ctrl.signal,
      ),
    ).rejects.toMatchObject({ name: "AbortError" });
    expect(seen).toEqual(["start", "token"]);
  });
});
