import { useEffect, useId } from "react";

import type { TokenEvent } from "../api/stream";
import { visiblePiece } from "../lib/sampling";
import { TopK } from "./TopK";

// GPT-2 124M: each cached token stores a key and a value vector per layer.
const N_LAYERS = 12;
const EMB_DIM = 768;
const BYTES_PER_TOKEN = N_LAYERS * 2 * EMB_DIM * 4; // float32 K and V: 72 KiB
const PLAY_MS = 450;

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  return `${Math.round(bytes / 1024)} KiB`;
}

interface Props {
  tokens: TokenEvent[];
  promptTokens: number;
  kvCache: boolean;
  /** 1-based step: the token being generated. */
  step: number;
  onStep: (step: number) => void;
  playing: boolean;
  onPlaying: (playing: boolean) => void;
}

/**
 * Step through a finished generation one token at a time, with what the model
 * had to process at each step and how the KV cache grows.
 */
export function ReplayPanel({ tokens, promptTokens, kvCache, step, onStep, playing, onPlaying }: Props) {
  const sliderId = useId();
  const total = tokens.length;
  const current = tokens[step - 1];

  useEffect(() => {
    if (!playing) return;
    if (step >= total) {
      onPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => onStep(step + 1), PLAY_MS);
    return () => window.clearTimeout(timer);
  }, [playing, step, total, onStep, onPlaying]);

  // Before step s the context holds the prompt plus the s-1 tokens generated so far.
  const context = promptTokens + step - 1;
  const processed = kvCache ? (step === 1 ? promptTokens : 1) : context;
  const cached = kvCache ? context : 0;
  const fullContext = Math.max(1, promptTokens + total - 1);

  return (
    <section className="replay" aria-label="Generation replay">
      <div className="replay-controls">
        <button type="button" className="button-quiet" onClick={() => onStep(Math.max(1, step - 1))} disabled={step <= 1} aria-label="Previous step">
          ‹ Prev
        </button>
        <button
          type="button"
          className="button-quiet replay-play"
          onClick={() => {
            if (!playing && step >= total) onStep(1);
            onPlaying(!playing);
          }}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <button type="button" className="button-quiet" onClick={() => onStep(Math.min(total, step + 1))} disabled={step >= total} aria-label="Next step">
          Next ›
        </button>
        <label htmlFor={sliderId} className="replay-step">
          Step <b>{step}</b> / {total}
        </label>
        <input
          id={sliderId}
          type="range"
          min={1}
          max={total}
          value={step}
          onChange={(e) => {
            onPlaying(false);
            onStep(Number(e.target.value));
          }}
        />
      </div>

      <div className="replay-body">
        <div className="replay-facts">
          <p>
            Picked <code className="piece">{visiblePiece(current?.token ?? "")}</code>
          </p>
          <dl className="replay-stats">
            <div>
              <dt>Tokens run through the model</dt>
              <dd>
                {processed}
                <span>{kvCache ? (step === 1 ? " (whole prompt, filling the cache)" : " (only the newest)") : " (the whole context again)"}</span>
              </dd>
            </div>
            <div>
              <dt>KV cache</dt>
              <dd>
                {kvCache ? (
                  <>
                    {cached} tokens <span>({formatBytes(cached * BYTES_PER_TOKEN)})</span>
                  </>
                ) : (
                  <span>off: nothing is reused between steps</span>
                )}
              </dd>
            </div>
          </dl>
          <div className="kv-meter" aria-hidden="true">
            <span className="kv-meter-prompt" style={{ width: `${(Math.min(context, promptTokens) / fullContext) * 100}%` }} />
            <span className="kv-meter-gen" style={{ width: `${(Math.max(0, context - promptTokens) / fullContext) * 100}%` }} />
          </div>
          <p className="replay-note">
            {kvCache
              ? "With the cache, each step adds one token's keys and values (72 KiB here) instead of recomputing the prefix."
              : "Without the cache, every step recomputes keys and values for the whole context."}
          </p>
        </div>
        {current && (
          <div className="replay-topk">
            <p className="replay-topk-title">Top candidates at this step</p>
            <TopK candidates={current.top5} chosenId={current.id} />
          </div>
        )}
      </div>
    </section>
  );
}
