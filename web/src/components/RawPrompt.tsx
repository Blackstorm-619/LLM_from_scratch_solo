import { END_OF_TEXT, promptParts } from "../lib/alpaca";

interface Props {
  instruction: string;
  input: string;
  /** The model's response so far; null before any run. */
  response: string | null;
  /** Prompt length in tokens, from the stream's `start` event. */
  promptTokens: number | null;
  responseTokens: number;
  /** The run ended without the model writing end-of-text (token limit or Stop). */
  stoppedEarly: boolean;
}

/** Padding shown after the first end-of-text: just enough to make the point. */
const PADS = 3;

const PART_CLASS = {
  template: "raw-template",
  instruction: "raw-instruction",
  input: "raw-input",
} as const;

/**
 * The exact text the instruction model reads, laid out as one training example
 * (book listing 7.5): prompt, response, one end-of-text token, then padding.
 * Every target up to and including that first end-of-text is in the loss; the
 * padding after it gets target -100 and is ignored.
 */
export function RawPrompt({ instruction, input, response, promptTokens, responseTokens, stoppedEarly }: Props) {
  const parts = promptParts(instruction, input);
  const hasResponse = response !== null && response.length > 0;
  const counts = promptTokens === null ? null : { prompt: promptTokens, response: responseTokens };

  return (
    <div className="raw">
      <div className="raw-head">
        <h2 className="raw-title">Raw prompt</h2>
        <ul className="raw-legend" aria-label="Key">
          <li>
            <span className="raw-key raw-key-loss" aria-hidden="true" /> in the training loss
          </li>
          <li>
            <span className="raw-key raw-key-masked" aria-hidden="true" /> target −100, ignored
          </li>
        </ul>
      </div>

      <pre className="raw-text" aria-label="The prompt sent to the model, followed by the response and padding as in training">
        <span className="raw-loss">
          {parts.map((p, i) => (
            <span key={i} className={PART_CLASS[p.kind]}>
              {p.text}
            </span>
          ))}
          {hasResponse ? (
            <span className="raw-response">{response}</span>
          ) : (
            <span className="raw-response is-placeholder">(the response)</span>
          )}
          <span className="raw-special raw-eos">{END_OF_TEXT}</span>
        </span>
        <span className="raw-boundary" role="img" aria-label="Masking starts here">
          <span className="raw-boundary-label" aria-hidden="true">
            −100 from here
          </span>
        </span>
        {Array.from({ length: PADS }, (_, i) => (
          <span key={i} className="raw-special raw-pad">
            {END_OF_TEXT}
          </span>
        ))}
      </pre>

      <ol className="loss-strip" aria-label="Tokens in one training example">
        <li className="seg seg-prompt" style={{ flexGrow: counts ? Math.max(counts.prompt, 1) : 3 }}>
          <span className="seg-bar" aria-hidden="true" />
          <span className="seg-label">
            Prompt{counts && <b>{counts.prompt}</b>}
          </span>
        </li>
        <li className="seg seg-response" style={{ flexGrow: counts ? Math.max(counts.response, 1) : 1 }}>
          <span className="seg-bar" aria-hidden="true" />
          <span className="seg-label">
            Response{counts && <b>{counts.response}</b>}
          </span>
        </li>
        <li className="seg seg-eos">
          <span className="seg-bar" aria-hidden="true" />
          <span className="seg-label">
            End<b>1</b>
          </span>
        </li>
        <li className="seg seg-pad">
          <span className="seg-bar" aria-hidden="true" />
          <span className="seg-label">Padding</span>
        </li>
      </ol>

      {stoppedEarly && (
        <p className="raw-note">
          This run ended before the model wrote <code>{END_OF_TEXT}</code>; the end token and padding show where
          training places them.
        </p>
      )}

      <p className="raw-note">
        In training, each example ends with one <code>{END_OF_TEXT}</code> and is padded with more of them to the
        longest example in its batch. The first one stays a target, so the model learns to stop; every later one
        becomes −100 and cross-entropy skips it. The prompt itself is still in the loss: the book's default, which
        this model was trained with. Masking the prompt is left as one of the chapter's exercises.
      </p>
    </div>
  );
}
