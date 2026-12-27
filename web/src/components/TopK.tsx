import type { Candidate } from "../api/types";
import { formatPercent, visiblePiece } from "../lib/sampling";

interface Props {
  candidates: Candidate[];
  /** Token id to emphasise (the one actually picked). */
  chosenId?: number;
}

/**
 * Candidates as rows of piece, bar and probability. Bars are relative to the most
 * likely candidate so close calls stay visible; the exact value is printed.
 */
export function TopK({ candidates, chosenId }: Props) {
  const maxP = Math.max(...candidates.map((c) => c.p), 1e-9);
  return (
    <ol className="topk">
      {candidates.map((c) => (
        <li key={c.id} className={c.id === chosenId ? "is-chosen" : undefined}>
          <code className="piece">{visiblePiece(c.piece)}</code>
          <span className="topk-bar" aria-hidden="true">
            <span style={{ width: `${Math.max((c.p / maxP) * 100, 2)}%` }} />
          </span>
          <span className="topk-p">{formatPercent(c.p)}</span>
        </li>
      ))}
    </ol>
  );
}
