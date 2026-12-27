import { type ReactNode, useLayoutEffect, useRef, useState } from "react";

import type { TokenEvent } from "../api/stream";
import { formatPercent, visiblePiece } from "../lib/sampling";

interface Props {
  prompt: string;
  tokens: TokenEvent[];
  streaming: boolean;
  /** Tint each token by its probability. */
  heat: boolean;
  /** The run used greedy decoding (changes what the probabilities mean). */
  greedy: boolean;
  /** Extra content for the popover of token `index` (later phases add views here). */
  renderDetail?: (index: number) => ReactNode;
}

/** Upper bounds of the five heat steps; the last step is everything above 0.8. */
export const HEAT_STEPS = [0.1, 0.3, 0.5, 0.8] as const;
export const HEAT_LABELS = ["under 10%", "10–30%", "30–50%", "50–80%", "80% and up"] as const;

function heatStep(p: number): number {
  const i = HEAT_STEPS.findIndex((bound) => p < bound);
  return i === -1 ? HEAT_STEPS.length : i;
}

const POPOVER_W = 264;

/**
 * The prompt followed by the generated tokens. Hovering a token, or moving
 * through them with the arrow keys, shows the five tokens the model ranked
 * highest at that step.
 */
export function TokenStream({ prompt, tokens, streaming, heat, greedy, renderDetail }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState<number | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  const activeToken = active === null ? undefined : tokens[active];

  useLayoutEffect(() => {
    const box = container.current;
    if (active === null || !box) {
      setPos(null);
      return;
    }
    const span = box.querySelector<HTMLElement>(`[data-i="${active}"]`);
    if (!span) return;
    const maxLeft = Math.max(0, box.clientWidth - POPOVER_W);
    setPos({ left: Math.min(span.offsetLeft, maxLeft), top: span.offsetTop + span.offsetHeight + 6 });
  }, [active, tokens.length]);

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (tokens.length === 0) return;
    const last = tokens.length - 1;
    const keys: Record<string, () => number | null> = {
      ArrowRight: () => (active === null ? 0 : Math.min(active + 1, last)),
      ArrowLeft: () => (active === null ? last : Math.max(active - 1, 0)),
      Home: () => 0,
      End: () => last,
      Escape: () => null,
    };
    const next = keys[e.key];
    if (next) {
      e.preventDefault();
      setActive(next());
    }
  };

  const chosenInTop = activeToken?.top5.some((c) => c.id === activeToken.id) ?? true;
  // Bars are relative to the most likely candidate so close calls stay visible;
  // the exact probability is printed beside each bar.
  const maxP = Math.max(...(activeToken?.top5.map((c) => c.p) ?? [1]), 1e-9);

  return (
    <div
      ref={container}
      className={heat ? "stream heat-on" : "stream"}
      tabIndex={tokens.length > 0 ? 0 : -1}
      role="group"
      aria-label="Generated text. Use the left and right arrow keys to inspect each token."
      onKeyDown={onKeyDown}
      onMouseOver={(e) => {
        const i = (e.target as HTMLElement).closest<HTMLElement>("[data-i]")?.dataset.i;
        if (i !== undefined) setActive(Number(i));
      }}
      onMouseLeave={() => setActive(null)}
      onBlur={() => setActive(null)}
    >
      <p className="stream-text">
        <span className="stream-prompt">{prompt}</span>
        {tokens.map((t, i) => (
          <span
            key={i}
            data-i={i}
            className={`tok heat-${heatStep(t.p)}${i === active ? " is-active" : ""}`}
          >
            {t.token}
          </span>
        ))}
        {streaming && <span className="caret" aria-hidden="true" />}
      </p>

      {activeToken && active !== null && pos && (
        <div
          className="popover"
          role="tooltip"
          aria-live="polite"
          style={{ left: pos.left, top: pos.top, width: POPOVER_W }}
        >
          <p className="popover-head">
            <code className="piece">{visiblePiece(activeToken.token)}</code>
            <span className="popover-meta">
              token {active + 1} of {tokens.length}
            </span>
          </p>
          <ol className="topk">
            {activeToken.top5.map((c) => (
              <li key={c.id} className={c.id === activeToken.id ? "is-chosen" : undefined}>
                <code className="piece">{visiblePiece(c.piece)}</code>
                <span className="topk-bar" aria-hidden="true">
                  <span style={{ width: `${Math.max((c.p / maxP) * 100, 2)}%` }} />
                </span>
                <span className="topk-p">{formatPercent(c.p)}</span>
              </li>
            ))}
          </ol>
          {!chosenInTop && (
            <p className="popover-note">
              Picked <code className="piece">{visiblePiece(activeToken.token)}</code> at {formatPercent(activeToken.p)}, outside the top five.
            </p>
          )}
          <p className="popover-note">
            {greedy
              ? "Model probabilities; greedy decoding takes the top one."
              : "Probabilities after temperature and top-k; the pick is a random draw from them."}
          </p>
          {renderDetail?.(active)}
        </div>
      )}
    </div>
  );
}

export function HeatLegend() {
  return (
    <div className="heat-legend" aria-label="Heat colours: probability of the chosen token">
      <span className="heat-legend-title">Probability of each picked token</span>
      <ol>
        {HEAT_LABELS.map((label, i) => (
          <li key={label}>
            <span className={`heat-swatch heat-${i}`} aria-hidden="true" />
            {label}
          </li>
        ))}
      </ol>
    </div>
  );
}
