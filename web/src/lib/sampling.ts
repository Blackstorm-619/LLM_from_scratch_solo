// The same next-token rule as llm/generation.py `_sample_next`, for the live preview.

/** The book's toy example (section 5.3.1): next-token scores after "every effort moves you". */
export const BOOK_VOCAB = ["closer", "every", "effort", "forward", "inches", "moves", "pizza", "toward", "you"];
export const BOOK_LOGITS = [4.51, 0.89, -1.9, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79];

/**
 * The distribution the next token is drawn from.
 *
 * Top-k keeps the k highest scores (ties with the k-th included, as in the book's
 * `logits < min_val` mask). Temperature 0 is greedy: all probability on the top token.
 */
export function samplingDistribution(logits: readonly number[], temperature: number, topK: number | null): number[] {
  let kept = logits.map((x) => x);
  if (topK !== null && topK < logits.length) {
    const threshold = [...logits].sort((a, b) => b - a)[topK - 1] ?? -Infinity;
    kept = logits.map((x) => (x < threshold ? -Infinity : x));
  }
  if (temperature <= 0) {
    const best = kept.indexOf(Math.max(...kept));
    return kept.map((_, i) => (i === best ? 1 : 0));
  }
  const scaled = kept.map((x) => x / temperature);
  const max = Math.max(...scaled);
  const exps = scaled.map((x) => (x === -Infinity ? 0 : Math.exp(x - max)));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

/** Show whitespace in a token piece: leading space as ␣, newline as ↵, tab as ⇥. */
export function visiblePiece(piece: string): string {
  if (piece === "") return "∅";
  return piece.replace(/ /g, "␣").replace(/\n/g, "↵").replace(/\t/g, "⇥");
}

export function formatPercent(p: number): string {
  if (p >= 0.995) return "100%";
  if (p >= 0.1) return `${(p * 100).toFixed(0)}%`;
  if (p >= 0.001) return `${(p * 100).toFixed(1)}%`;
  return p > 0 ? "<0.1%" : "0%";
}
