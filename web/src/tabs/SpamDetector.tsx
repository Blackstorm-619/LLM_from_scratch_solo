import { useEffect, useId, useRef, useState } from "react";

import { ApiError, api } from "../api/client";
import type { ClassifyResponse } from "../api/types";
import { ErrorNotice } from "../components/ErrorNotice";
import { TabHeader } from "../components/TabHeader";
import { useHealthContext, useModel } from "../hooks/useHealth";
import { tabFor } from "./tabs";

const MAX_TEXT_CHARS = 2000; // api/schemas.py MAX_TEXT_CHARS
const SPAM = "spam";
const NOT_SPAM = "not spam";

interface SpamPreset {
  id: string;
  label: string;
  text: string;
  /** The label the book reports for this text, if it is a book example. */
  book: string | null;
  source: string;
}

const PRESETS: readonly SpamPreset[] = [
  {
    id: "book-spam",
    label: "Cash prize",
    text: "You are a winner you have been specially selected to receive $1000 cash or a $2000 award.",
    book: SPAM,
    source: "Book section 6.8; the book's model labels it spam",
  },
  {
    id: "book-ham",
    label: "Dinner plans",
    text: "Hey, just wanted to check if we're still on for dinner tonight? Let me know!",
    book: NOT_SPAM,
    source: "Book section 6.8; the book's model labels it not spam",
  },
  {
    id: "data-spam",
    label: "FA Cup",
    text: "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's",
    book: null,
    source: "SMS Spam Collection, labelled spam (may be in the training split)",
  },
  {
    id: "data-ham",
    label: "On my way",
    text: "I'm gonna be home soon and i don't want to talk about this stuff anymore tonight, k? I've cried enough today.",
    book: null,
    source: "SMS Spam Collection, labelled ham (may be in the training split)",
  },
];

type Result =
  | { status: "idle" }
  | { status: "loading"; text: string }
  | { status: "done"; text: string; data: ClassifyResponse; preset: SpamPreset | null }
  | { status: "error"; text: string; error: ApiError };

function toApiError(err: unknown): ApiError {
  if (err instanceof ApiError) return err;
  return new ApiError(0, "client_error", err instanceof Error ? err.message : String(err));
}

function percent(p: number): string {
  return `${(p * 100).toFixed(1)}%`;
}

function testAccuracy(metadata: Record<string, unknown> | undefined): number | null {
  const metrics = metadata?.metrics;
  if (typeof metrics !== "object" || metrics === null) return null;
  const value = (metrics as Record<string, unknown>).test_accuracy;
  return typeof value === "number" ? value : null;
}

/** Spam share and not-spam share of one message, as one split bar. */
function ConfidenceBar({ probabilities }: { probabilities: Record<string, number> }) {
  const spam = probabilities[SPAM] ?? 0;
  const ham = probabilities[NOT_SPAM] ?? 1 - spam;
  return (
    <figure className="confidence">
      <div className="confidence-labels" aria-hidden="true">
        <span>
          Spam <b>{percent(spam)}</b>
        </span>
        <span>
          Not spam <b>{percent(ham)}</b>
        </span>
      </div>
      <div className="confidence-bar" aria-hidden="true">
        {spam > 0 && <span className="confidence-spam" style={{ flexGrow: spam }} />}
        {ham > 0 && <span className="confidence-ham" style={{ flexGrow: ham }} />}
      </div>
      <figcaption className="sr-only">
        Spam probability {percent(spam)}, not spam probability {percent(ham)}.
      </figcaption>
    </figure>
  );
}

export function SpamDetector() {
  const tab = tabFor("spam");
  const textId = useId();
  const health = useHealthContext();
  const model = useModel("classifier");
  const [text, setText] = useState(PRESETS[0]?.text ?? "");
  const [result, setResult] = useState<Result>({ status: "idle" });
  const controller = useRef<AbortController | null>(null);

  useEffect(() => () => controller.current?.abort(), []);

  const modelReady = health.phase === "up" && model?.loaded === true;
  const loading = result.status === "loading";
  const canClassify = modelReady && text.trim().length > 0 && !loading;
  const selected = PRESETS.find((p) => p.text === text) ?? null;
  const accuracy = testAccuracy(model?.metadata);

  const classify = async (message: string = text) => {
    if (!modelReady || message.trim().length === 0) return;
    controller.current?.abort();
    const ctrl = new AbortController();
    controller.current = ctrl;
    const preset = PRESETS.find((p) => p.text === message) ?? null;
    setResult({ status: "loading", text: message });
    try {
      const data = await api.classify(message, ctrl.signal);
      if (!ctrl.signal.aborted) setResult({ status: "done", text: message, data, preset });
    } catch (err) {
      if (!ctrl.signal.aborted) setResult({ status: "error", text: message, error: toApiError(err) });
    }
  };

  const stale = result.status === "done" && result.text !== text;
  const isSpam = result.status === "done" && result.data.label === SPAM;
  const book = result.status === "done" ? result.preset?.book ?? null : null;

  return (
    <>
      <TabHeader tab={tab} />

      <div className="spam task-split">
        <section className="composer" aria-label="Message">
          <label htmlFor={textId} className="sr-only">
            Message
          </label>
          <textarea
            id={textId}
            className="composer-input prompt-input"
            value={text}
            maxLength={MAX_TEXT_CHARS}
            rows={3}
            placeholder="Paste a text message…"
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                e.preventDefault();
                if (canClassify) void classify();
              }
            }}
          />
          {selected && <p className="composer-note">{selected.source}.</p>}
          <div className="composer-footer">
            <div className="chips" role="group" aria-label="Example messages">
              {PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className="chip"
                  aria-pressed={selected?.id === p.id}
                  title={p.source}
                  onClick={() => setText(p.text)}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div className="composer-actions">
              <button
                type="button"
                className="button-primary"
                onClick={() => void classify()}
                disabled={!canClassify}
                title="Ctrl+Enter"
              >
                {loading ? "Classifying…" : "Classify"}
              </button>
            </div>
          </div>
        </section>

        <section className="output" aria-label="Verdict" aria-busy={loading}>
          <div className="section-bar">
            <h2 className="section-label">Verdict</h2>
            {accuracy !== null && (
              <p className="accuracy" title="Accuracy of this model on the held-out test set">
                Test accuracy <b>{(accuracy * 100).toFixed(2)}%</b>
              </p>
            )}
          </div>

          {result.status === "idle" && <p className="empty">The verdict appears here.</p>}

          {result.status === "loading" && (
            <p className="empty" role="status">
              Classifying…
            </p>
          )}

          {result.status === "error" && <ErrorNotice error={result.error} onRetry={() => void classify(result.text)} />}

          {result.status === "done" && (
            <div className={stale ? "verdict-hero is-stale" : "verdict-hero"} role="status">
              <p className="verdict-label">
                <span className={isSpam ? "verdict-dot is-spam" : "verdict-dot"} aria-hidden="true" />
                {isSpam ? "Spam" : "Not spam"}
                <span className="verdict-confidence">{percent(result.data.confidence)} confident</span>
              </p>
              <ConfidenceBar probabilities={result.data.probabilities} />
              {book !== null && (
                <p className={book === result.data.label ? "verdict verdict-ok" : "verdict verdict-warn"}>
                  <span className="verdict-icon" aria-hidden="true">
                    {book === result.data.label ? "✓" : "≠"}
                  </span>
                  {book === result.data.label
                    ? `Same label as the book: ${book}.`
                    : `The book's model labels this ${book}.`}
                </p>
              )}
              {stale && <p className="stale-note">The message has changed since this verdict. Classify it again to update.</p>}
            </div>
          )}
        </section>
      </div>
    </>
  );
}
