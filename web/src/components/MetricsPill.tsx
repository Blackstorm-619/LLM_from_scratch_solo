import type { FinishReason } from "../api/types";
import type { GenerationMetrics, GenerationStatus } from "../hooks/useGeneration";

interface Props {
  metrics: GenerationMetrics;
  status: GenerationStatus;
  finishReason: FinishReason | null;
  /** Whether the run used the KV cache (from the `start` event); null if unknown. */
  kvCache: boolean | null;
}

const ENDINGS: Record<FinishReason, string> = {
  eos: "reached end of text",
  length: "hit the token limit",
};

function ending(status: GenerationStatus, finishReason: FinishReason | null): string | null {
  if (status === "streaming") return "generating";
  if (status === "stopped") return "stopped";
  if (status === "error") return "failed";
  return finishReason ? ENDINGS[finishReason] : null;
}

/** Live speed, token count and time for a generation. */
export function MetricsPill({ metrics, status, finishReason, kvCache }: Props) {
  const tps = metrics.tokensPerS;
  const end = ending(status, finishReason);
  return (
    <p className="metrics" aria-live="off" title={metrics.final ? "Timed by the server" : "Live estimate in the browser"}>
      <span className="metric">
        <b>{tps === null ? "–" : tps.toFixed(1)}</b> tok/s
      </span>
      <span className="metric">
        <b>{metrics.tokens}</b> {metrics.tokens === 1 ? "token" : "tokens"}
      </span>
      <span className="metric">
        <b>{Math.round(metrics.elapsedMs).toLocaleString("en-US")}</b> ms
      </span>
      {kvCache !== null && <span className="metric">KV cache {kvCache ? "on" : "off"}</span>}
      {end && <span className="metric metric-end">{end}</span>}
    </p>
  );
}
