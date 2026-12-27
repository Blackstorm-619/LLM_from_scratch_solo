import { useMemo, useState } from "react";

import { BOOK_LOGITS, BOOK_VOCAB, formatPercent, samplingDistribution } from "../lib/sampling";

interface Props {
  temperature: number;
  topK: number | null;
}

const ROW = 24;
const BAR = 14;
const LABEL_W = 64;
const VALUE_W = 44;
const WIDTH = 300;
const PLOT_W = WIDTH - LABEL_W - VALUE_W;
const DIVIDER = 18;

/** Rows sorted by score, highest first, so top-k cuts a contiguous tail. */
const ORDER = BOOK_LOGITS.map((logit, i) => ({ i, logit })).sort((a, b) => b.logit - a.logit);

/**
 * Live preview of how temperature and top-k reshape a next-token distribution,
 * on the book's 9-word example (section 5.3, figure 5.14).
 */
export function ProbabilityPreview({ temperature, topK }: Props) {
  const [hover, setHover] = useState<number | null>(null);
  const probs = useMemo(() => samplingDistribution(BOOK_LOGITS, temperature, topK), [temperature, topK]);
  const keptCount = topK === null ? ORDER.length : Math.min(topK, ORDER.length);
  const cut = keptCount < ORDER.length;
  const height = ORDER.length * ROW + (cut ? DIVIDER : 0);
  const top = ORDER[0];
  const greedyWord = top ? BOOK_VOCAB[top.i] : "";

  const y = (rank: number) => rank * ROW + (cut && rank >= keptCount ? DIVIDER : 0);

  return (
    <figure className="preview">
      <figcaption>
        <span className="preview-title">What these settings do</span>
        <span className="preview-caption">
          The book's example: scores for nine candidate words after "every effort moves you" (section 5.3).
        </span>
      </figcaption>
      <svg
        viewBox={`0 0 ${WIDTH} ${height}`}
        width="100%"
        role="img"
        aria-label={`Probability of each candidate word at temperature ${temperature}${topK === null ? "" : `, top-k ${topK}`}`}
        onMouseLeave={() => setHover(null)}
      >
        {ORDER.map(({ i }, rank) => {
          const p = probs[i] ?? 0;
          const word = BOOK_VOCAB[i] ?? "";
          const isCut = rank >= keptCount;
          const w = Math.max(0, p * PLOT_W);
          const rowY = y(rank);
          const showValue = !isCut && (p >= 0.05 || hover === rank);
          return (
            <g key={word} className={isCut ? "preview-row is-cut" : "preview-row"} onMouseEnter={() => setHover(rank)}>
              <title>{`${word}: ${isCut ? "cut by top-k" : formatPercent(p)}`}</title>
              {/* Hit target: the whole row, larger than the bar. */}
              <rect x={0} y={rowY} width={WIDTH} height={ROW} className={hover === rank ? "preview-hit is-hover" : "preview-hit"} />
              <text x={LABEL_W - 8} y={rowY + ROW / 2} className="preview-label" textAnchor="end" dominantBaseline="central">
                {word}
              </text>
              <line x1={LABEL_W} x2={LABEL_W} y1={rowY + 4} y2={rowY + ROW - 4} className="preview-axis" />
              {w > 0.5 && (
                <path
                  className="preview-bar"
                  d={barPath(LABEL_W, rowY + (ROW - BAR) / 2, w, BAR)}
                />
              )}
              {showValue && (
                <text x={LABEL_W + w + 6} y={rowY + ROW / 2} className="preview-value" dominantBaseline="central">
                  {formatPercent(p)}
                </text>
              )}
            </g>
          );
        })}
        {cut && (
          <g className="preview-divider">
            <line x1={LABEL_W} x2={WIDTH} y1={keptCount * ROW + DIVIDER / 2} y2={keptCount * ROW + DIVIDER / 2} />
            <text x={WIDTH} y={keptCount * ROW + DIVIDER / 2 - 3} textAnchor="end">
              cut by top-k
            </text>
          </g>
        )}
      </svg>
      <p className="preview-note">
        {temperature === 0
          ? `Greedy: always "${greedyWord}".`
          : temperature < 1
            ? "Below 1, the likeliest words take even more of the probability."
            : temperature > 1
              ? "Above 1, the probability spreads out, so unlikely words get picked more."
              : "At 1, these are the model's own probabilities."}
      </p>
      <table className="sr-only">
        <caption>Probability of each candidate word</caption>
        <tbody>
          {ORDER.map(({ i }, rank) => (
            <tr key={i}>
              <th scope="row">{BOOK_VOCAB[i]}</th>
              <td>{rank >= keptCount ? "cut by top-k" : formatPercent(probs[i] ?? 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}

/** A horizontal bar: square at the baseline (left), 4px rounded data end (right). */
function barPath(x: number, y: number, w: number, h: number): string {
  const r = Math.min(4, w, h / 2);
  return `M${x},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} H${x} Z`;
}
