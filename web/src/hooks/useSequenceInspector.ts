import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { ApiError, api } from "../api/client";
import type { TokenEvent } from "../api/stream";
import type { AttentionResponse, LogitLensResponse, NeighborsResponse } from "../api/types";

/** The logit lens layers the UI shows (GPT-2 124M: first, 1/3, 2/3, last). */
export const LENS_LAYERS = [1, 4, 8, 12] as const;
/** api/schemas.py MAX_INSPECT_TOKENS. */
export const MAX_INSPECT_TOKENS = 256;

export type LoadState<T> =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "ready"; data: T }
  | { status: "unavailable"; reason: string }
  | { status: "error"; error: ApiError };

function asApiError(err: unknown): ApiError {
  return err instanceof ApiError ? err : new ApiError(0, "client_error", String(err));
}

function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

/**
 * Glass-box data for one finished generation: the exact token ids of prompt +
 * output, and on demand the logit lens, attention weights and embedding neighbours.
 *
 * Nothing is fetched until asked for, and everything resets when the output changes.
 */
export function useSequenceInspector(prompt: string, tokens: TokenEvent[], ready: boolean) {
  const genIds = useMemo(() => tokens.map((t) => t.id), [tokens]);
  const key = ready && genIds.length > 0 ? `${prompt}\u0000${genIds.join(",")}` : null;

  // State is stored with the output it belongs to, so a new output never shows the
  // previous one's data, not even for one render.
  const [lensEntry, setLensEntry] = useState<{ key: string | null; state: LoadState<LogitLensResponse> }>({
    key: null,
    state: { status: "idle" },
  });
  const [lenEntry, setLenEntry] = useState<{ key: string | null; len: number | null }>({ key: null, len: null });
  const lens: LoadState<LogitLensResponse> = lensEntry.key === key ? lensEntry.state : { status: "idle" };
  const promptLen = lenEntry.key === key ? lenEntry.len : null;

  // Created lazily per output (not in an effect: children's effects run before ours,
  // so a panel mounting in the same commit would find no controller).
  const controller = useRef<{ key: string; ctrl: AbortController } | null>(null);
  const idsPromise = useRef<{ key: string; ids: Promise<number[]> } | null>(null);

  const signalFor = useCallback((k: string): AbortSignal => {
    if (controller.current?.key !== k) {
      controller.current?.ctrl.abort();
      controller.current = { key: k, ctrl: new AbortController() };
    }
    return controller.current.ctrl.signal;
  }, []);

  // Abort requests for an output once it is replaced (or on unmount).
  useEffect(
    () => () => {
      if (key && controller.current?.key === key) {
        controller.current.ctrl.abort();
        controller.current = null;
        idsPromise.current = null;
      }
    },
    [key],
  );

  /** Prompt ids (from /api/tokenize, same encoder as generation) followed by the output ids. */
  const sequenceIds = useCallback((): Promise<number[]> => {
    if (!key) return Promise.reject(new ApiError(0, "client_error", "Nothing to inspect yet"));
    if (idsPromise.current?.key !== key) {
      const k = key;
      const ids = api.tokenize(prompt, signalFor(k)).then((res) => {
        setLenEntry({ key: k, len: res.count });
        return [...res.tokens.map((t) => t.id), ...genIds];
      });
      ids.catch(() => {
        if (idsPromise.current?.key === k) idsPromise.current = null; // allow a retry
      });
      idsPromise.current = { key: k, ids };
    }
    return idsPromise.current.ids;
  }, [key, prompt, genIds, signalFor]);

  const loadLens = useCallback(async () => {
    // Only from idle: an error stays shown instead of retrying in a loop.
    if (!key || lens.status !== "idle") return;
    const k = key;
    const set = (state: LoadState<LogitLensResponse>) => setLensEntry({ key: k, state });
    const signal = signalFor(k);
    set({ status: "loading" });
    try {
      const ids = await sequenceIds();
      if (ids.length > MAX_INSPECT_TOKENS) {
        set({ status: "unavailable", reason: `Too long to inspect: ${ids.length} tokens, limit ${MAX_INSPECT_TOKENS}.` });
        return;
      }
      const data = await api.logitLens({ token_ids: ids, layers: [...LENS_LAYERS], top_n: 5 }, signal);
      if (!signal.aborted) set({ status: "ready", data });
    } catch (err) {
      if (!isAbort(err) && !signal.aborted) set({ status: "error", error: asApiError(err) });
    }
  }, [key, lens.status, sequenceIds, signalFor]);

  const loadAttention = useCallback(
    async (layer: number, head: number | null): Promise<AttentionResponse> => {
      const ids = await sequenceIds();
      if (ids.length > MAX_INSPECT_TOKENS) {
        throw new ApiError(0, "client_error", `Too long to inspect: ${ids.length} tokens, limit ${MAX_INSPECT_TOKENS}.`);
      }
      const req = head === null ? { token_ids: ids, layer } : { token_ids: ids, layer, head };
      return api.attention(req, key ? signalFor(key) : undefined);
    },
    [key, sequenceIds, signalFor],
  );

  const neighbors = useCallback(
    (tokenId: number): Promise<NeighborsResponse> =>
      api.neighbors({ token_id: tokenId, k: 8 }, key ? signalFor(key) : undefined),
    [key, signalFor],
  );

  return { ready: key !== null, promptLen, lens, loadLens, loadAttention, neighbors };
}

export type SequenceInspector = ReturnType<typeof useSequenceInspector>;
