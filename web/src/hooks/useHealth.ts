import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";

import { ApiError, api } from "../api/client";
import type { HealthResponse, ModelInfo, ModelRole } from "../api/types";

const POLL_UP_MS = 10_000;
const POLL_DOWN_MS = 4_000;
/** Refresh /api/models at least this often, e.g. to pick up a new eval sidecar. */
const MODELS_MAX_AGE_MS = 60_000;

export type HealthPhase = "connecting" | "up" | "down";

export interface HealthState {
  phase: HealthPhase;
  health: HealthResponse | null;
  models: ModelInfo[] | null;
  /** Why the last check failed, when phase is "down". */
  error: ApiError | null;
  checking: boolean;
  /** Check again now instead of waiting for the next poll. */
  retry: () => void;
}

const initial: HealthState = {
  phase: "connecting",
  health: null,
  models: null,
  error: null,
  checking: true,
  retry: () => {},
};

export const HealthContext = createContext<HealthState>(initial);

export function useHealthContext(): HealthState {
  return useContext(HealthContext);
}

/** The model for a role, or null while models are unknown. */
export function useModel(role: ModelRole): ModelInfo | null {
  const { models } = useHealthContext();
  return models?.find((m) => m.name === role) ?? null;
}

function sameModels(a: HealthResponse | null, b: HealthResponse): boolean {
  return a !== null && a.models_loaded.join() === b.models_loaded.join();
}

async function fetchModels(signal: AbortSignal): Promise<ModelInfo[] | null> {
  try {
    return await api.models(signal);
  } catch (err) {
    if (signal.aborted) throw err;
    return null; // health is what decides up/down; keep the last known models
  }
}

/**
 * Poll /api/health: every 10 s while the API is up, every 4 s while it is down,
 * not at all while the page is hidden. /api/models is fetched when the set of
 * loaded models changes and at least once a minute; a failed models fetch keeps
 * the previous list instead of marking the API down.
 */
export function useHealthPolling(): HealthState {
  const [state, setState] = useState<Omit<HealthState, "retry">>(initial);
  const healthRef = useRef<HealthResponse | null>(null);
  const modelsAt = useRef(0);
  const timer = useRef<number | undefined>(undefined);
  const controller = useRef<AbortController | null>(null);

  const check = useCallback(async () => {
    window.clearTimeout(timer.current);
    controller.current?.abort();
    const ctrl = new AbortController();
    controller.current = ctrl;
    setState((s) => ({ ...s, checking: true }));

    let up = false;
    try {
      const health = await api.health(ctrl.signal);
      const stale =
        !sameModels(healthRef.current, health) || Date.now() - modelsAt.current > MODELS_MAX_AGE_MS;
      const models = stale ? await fetchModels(ctrl.signal) : null;
      if (models) modelsAt.current = Date.now();
      healthRef.current = health;
      up = true;
      setState((s) => ({
        phase: "up",
        health,
        models: models ?? s.models,
        error: null,
        checking: false,
      }));
    } catch (err) {
      if (ctrl.signal.aborted) return;
      healthRef.current = null;
      modelsAt.current = 0;
      const error = err instanceof ApiError ? err : new ApiError(0, "unreachable", String(err));
      setState({ phase: "down", health: null, models: null, error, checking: false });
    }
    if (!document.hidden) {
      timer.current = window.setTimeout(() => void check(), up ? POLL_UP_MS : POLL_DOWN_MS);
    }
  }, []);

  useEffect(() => {
    void check();
    const onVisible = () => {
      if (!document.hidden) void check();
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      document.removeEventListener("visibilitychange", onVisible);
      window.clearTimeout(timer.current);
      controller.current?.abort();
    };
  }, [check]);

  const retry = useCallback(() => void check(), [check]);
  return useMemo(() => ({ ...state, retry }), [state, retry]);
}
