// The title as GPT-2 actually reads it: its six BPE tokens (ids from tiktoken "gpt2").
// A token's leading space belongs to it, so the tint covers the space too.
const TOKENS: readonly [number, string][] = [
  [38, "G"],
  [11571, "PT"],
  [12, "-"],
  [17, "2"],
  [422, " from"],
  [12692, " scratch"],
];

export function Wordmark() {
  return (
    <a className="wordmark" href="#/playground" aria-label="GPT-2 from scratch, home">
      <span className="wordmark-tokens" aria-hidden="true">
        {TOKENS.map(([id, piece]) => (
          <span key={id} className="wordmark-token" title={`token ${id}`}>
            {piece}
          </span>
        ))}
      </span>
      <span className="wordmark-caption">after Sebastian Raschka's book</span>
    </a>
  );
}
