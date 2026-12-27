import { type ReactNode, useLayoutEffect, useRef, useState } from "react";

import type { TokenEvent } from "../api/stream";
import { formatPercent, visiblePiece } from "../lib/sampling";
import { TopK } from "./TopK";

interface Props {
  prompt: string;
  tokens: TokenEvent[];
  streaming: boolean;
  /** Tint each token by its probability. */
  heat: boolean;
  /** The run used greedy decoding (changes what the probabilities mean). */
  greedy: boolean;
  /** Extra content for the popover of token `index` (the logit lens). */
  renderDetail?: (index: number) => ReactNode;
  /** Keys the stream doesn't handle itself (return true if handled). */
  onExtraKey?: (key: string) => boolean;
  /** Clicking (or Enter on) a token. */
  onTokenClick?: (index: number) => void;
  /** A token to keep marked, e.g. the one whose neighbours are shown. */
  markedIndex?: number | null;
  /** First token that differs from the compared output; later ones are marked too. */
  divergeAt?: number | null;
  /** Replay: show only this many tokens, the last one as the current step. */
  visibleCount?: number | null;
}

/** Upper bounds of the five heat steps; the last step is everything above 0.8. */
export const HEAT_STEPS = [0.1, 0.3, 0.5, 0.8] as const;
export const HEAT_LABELS = ["under 10%", "10–30%", "30–50%", "50–80%", "80% and up"] as const;

function heatStep(p: number): number {
  const i = HEAT_STEPS.findIndex((bound) => p < bound);
  return i === -1 ? HEAT_STEPS.length : i;
}

const POPOVER_W = 280;

function tokenClass(i: number, t: TokenEvent, props: Props, active: number | null): string {
  const classes = ["tok", `heat-${heatStep(t.p)}`];
  if (i === active) classes.push("is-active");
  if (i === props.markedIndex) classes.push("is-marked");
  if (props.divergeAt != null && i >= props.divergeAt) {
    classes.push(i === props.divergeAt ? "is-diverge-start" : "is-diverged");
  }
  if (props.visibleCount != null && i === props.visibleCount - 1) classes.push("is-step");
  return classes.join(" ");
}

/**
 * The prompt followed by the generated tokens. Hovering a token, or moving
 * through them with the arrow keys, shows the five tokens the model ranked
 * highest at that step.
 */
export function TokenStream(props: Props) {
  const { prompt, tokens, streaming, heat, greedy, renderDetail, onExtraKey, onTokenClick, visibleCount } = props;
  const container = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState<number | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  const popover = useRef<HTMLDivElement>(null);
  const shown = visibleCount == null ? tokens : tokens.slice(0, visibleCount);
  const activeToken = active === null ? undefined : shown[active];

  useLayoutEffect(() => {
    const box = container.current;
    if (active === null || !box) {
      setPos(null);
      return;
    }
    const span = box.querySelector<HTMLElement>(`[data-i="${active}"]`);
    if (!span) return;
    const maxLeft = Math.max(0, box.clientWidth - POPOVER_W);
    // Directly under the token (no gap), so the pointer can move into the popover.
    setPos({ left: Math.min(span.offsetLeft, maxLeft), top: span.offsetTop + span.offsetHeight + 1 });
  }, [active, shown.length]);

  // Not enough room below the token in the window: open above it instead.
  // Computed from the active token alone (never the previous `pos`), so a
  // stale position from the last token can't leak in.
  useLayoutEffect(() => {
    const pop = popover.current;
    const box = container.current;
    if (!pop || !box || !pos || active === null) return;
    const span = box.querySelector<HTMLElement>(`[data-i="${active}"]`);
    if (!span) return;
    const left = Math.min(span.offsetLeft, Math.max(0, box.clientWidth - POPOVER_W));
    const height = pop.getBoundingClientRect().height;
    const rect = span.getBoundingClientRect();
    const fitsBelow = rect.bottom + 1 + height <= window.innerHeight;
    const fitsAbove = rect.top - height - 1 >= 0;
    const top = !fitsBelow && fitsAbove ? span.offsetTop - height - 1 : span.offsetTop + span.offsetHeight + 1;
    if (top !== pos.top || left !== pos.left) setPos({ left, top });
  }, [pos, active]);

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (shown.length === 0) return;
    const last = shown.length - 1;
    const moves: Record<string, () => number | null> = {
      ArrowRight: () => (active === null ? 0 : Math.min(active + 1, last)),
      ArrowLeft: () => (active === null ? last : Math.max(active - 1, 0)),
      Home: () => 0,
      End: () => last,
      Escape: () => null,
    };
    const move = moves[e.key];
    if (move) {
      e.preventDefault();
      setActive(move());
    } else if (e.key === "Enter" && active !== null && onTokenClick) {
      e.preventDefault();
      onTokenClick(active);
    } else if (active !== null && onExtraKey?.(e.key)) {
      e.preventDefault();
    }
  };

  const chosenInTop = activeToken?.top5.some((c) => c.id === activeToken.id) ?? true;

  return (
    <div
      ref={container}
      className={heat ? "stream heat-on" : "stream"}
      tabIndex={shown.length > 0 ? 0 : -1}
      role="group"
      aria-label={`Generated text. Use the left and right arrow keys to inspect each token${onTokenClick ? ", Enter for similar tokens" : ""}.`}
      onKeyDown={onKeyDown}
      onMouseOver={(e) => {
        const i = (e.target as HTMLElement).closest<HTMLElement>("[data-i]")?.dataset.i;
        if (i !== undefined) setActive(Number(i));
      }}
      onClick={(e) => {
        const i = (e.target as HTMLElement).closest<HTMLElement>("[data-i]")?.dataset.i;
        if (i !== undefined) onTokenClick?.(Number(i));
      }}
      onMouseLeave={() => setActive(null)}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setActive(null);
      }}
    >
      <p className="stream-text">
        <span className="stream-prompt">{prompt}</span>
        {shown.map((t, i) => (
          <span key={i} data-i={i} className={tokenClass(i, t, props, active)}>
            {t.token}
          </span>
        ))}
        {streaming && <span className="caret" aria-hidden="true" />}
      </p>

      {activeToken && active !== null && pos && (
        <div ref={popover} className="popover" role="tooltip" style={{ left: pos.left, top: pos.top, width: POPOVER_W }}>
          <p className="popover-head">
            <code className="piece">{visiblePiece(activeToken.token)}</code>
            <span className="popover-meta">
              token {active + 1} of {shown.length}
            </span>
          </p>
          <TopK candidates={activeToken.top5} chosenId={activeToken.id} />
          {!chosenInTop && (
            <p className="popover-note">
              Picked <code className="piece">{visiblePiece(activeToken.token)}</code> at {formatPercent(activeToken.p)},
              outside the top five.
            </p>
          )}
          <p className="popover-note">
            {greedy
              ? "Model probabilities; greedy decoding takes the top one."
              : "Probabilities after temperature and top-k; the pick is a random draw from them."}
          </p>
          {renderDetail?.(active)}
          {onTokenClick && <p className="popover-note">Click the token for similar tokens.</p>}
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
