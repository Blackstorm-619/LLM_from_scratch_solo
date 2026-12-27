import { BENCHMARK, type BenchmarkPhase, type KvBenchmarkResult } from "../hooks/useKvBenchmark";
import { Switch } from "./Switch";

interface Props {
  enabled: boolean;
  onEnabled: (enabled: boolean) => void;
  result: KvBenchmarkResult | null;
  phase: BenchmarkPhase;
  running: boolean;
  /** Generation in progress or API unavailable. */
  busy: boolean;
  onMeasure: () => void;
  onCancel: () => void;
}

const PHASE_TEXT: Partial<Record<BenchmarkPhase, string>> = {
  warmup: "Warming up…",
  cached: "Timing with the cache…",
  uncached: "Timing without the cache…",
};

/** KV cache on/off, plus the speedup measured on this server. */
export function KvCacheControl({ enabled, onEnabled, result, phase, running, busy, onMeasure, onCancel }: Props) {
  const detail = result
    ? `Measured on ${result.device.toUpperCase()}: ${result.cachedTps.toFixed(1)} tok/s with the cache, ${result.uncachedTps.toFixed(1)} without, over ${result.tokens} greedy tokens of "${BENCHMARK.prompt}".`
    : undefined;

  return (
    <div className="kv">
      <Switch
        checked={enabled}
        onChange={onEnabled}
        label="KV cache"
        disabled={running}
        description="Reuse the keys and values of earlier tokens instead of recomputing the whole prefix each step. Same output, less work."
      />
      {running ? (
        <span className="kv-status" role="status">
          {PHASE_TEXT[phase]}
          <button type="button" className="link-button" onClick={onCancel}>
            Cancel
          </button>
        </span>
      ) : result ? (
        <span className="kv-status">
          <span className="kv-badge" title={detail}>
            {result.speedup.toFixed(1)}× faster
          </span>
          <span className="sr-only">{detail}</span>
          <button
            type="button"
            className="icon-button icon-button-sm"
            aria-label="Measure again"
            title="Measure again"
            onClick={onMeasure}
            disabled={busy}
          >
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true">
              <path
                d="M13 8a5 5 0 1 1-1.46-3.54M13 2.5v3h-3"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </button>
        </span>
      ) : (
        <button type="button" className="link-button" onClick={onMeasure} disabled={busy}>
          Measure the speedup
        </button>
      )}
    </div>
  );
}
