import { useId, useState } from "react";

import { ErrorNotice } from "../components/ErrorNotice";
import { MetricsPill } from "../components/MetricsPill";
import { RawPrompt } from "../components/RawPrompt";
import { Switch } from "../components/Switch";
import { TokenStream } from "../components/TokenStream";
import { type GenerationState, useGeneration } from "../hooks/useGeneration";
import { useHealthContext, useModel } from "../hooks/useHealth";
import { formatPrompt } from "../lib/alpaca";
import { INSTRUCT_PRESETS, type InstructPreset, PRESET_SOURCE } from "./instructPresets";
import { tabFor } from "./tabs";

const MAX_FIELD_CHARS = 2000; // api/schemas.py MAX_TEXT_CHARS
const MAX_BASE_PROMPT_CHARS = 2000; // GenerateRequest.prompt limit
// The book's evaluation settings: greedy decoding. 128 new tokens is enough for
// every test-set answer and stays under the base model's 200-token limit.
const MAX_NEW_TOKENS = 128;

interface RunInfo {
  instruction: string;
  input: string;
  /** The full Alpaca prompt, as the model reads it. */
  prompt: string;
  preset: InstructPreset | null;
}

function finished(state: GenerationState): boolean {
  return state.status === "done" || state.status === "stopped";
}

function responseText(state: GenerationState): string {
  return state.tokens.map((t) => t.token).join("");
}

export function Instruct() {
  const tab = tabFor("instruct");
  const instructionId = useId();
  const inputId = useId();
  const health = useHealthContext();
  const model = useModel("instruct");
  const baseModel = useModel("base");
  const first = INSTRUCT_PRESETS[0];
  const [instruction, setInstruction] = useState(first?.instruction ?? "");
  const [input, setInput] = useState(first?.input ?? "");
  const [run, setRun] = useState<RunInfo | null>(null);
  const [showRaw, setShowRaw] = useState(false);
  const [compare, setCompare] = useState(false);

  const sft = useGeneration("/api/instruct/stream");
  const base = useGeneration("/api/generate/stream");
  const { state } = sft;

  const streaming = state.status === "streaming" || base.state.status === "streaming";
  const up = health.phase === "up";
  const modelReady = up && model?.loaded === true;
  const baseReady = up && baseModel?.loaded === true;
  const canGenerate = modelReady && instruction.trim().length > 0 && !streaming;
  const selected = INSTRUCT_PRESETS.find((p) => p.instruction === instruction && p.input === input) ?? null;
  const fitsBase = (r: RunInfo) => r.prompt.length <= MAX_BASE_PROMPT_CHARS;

  const runBase = (r: RunInfo) =>
    base.run({ prompt: r.prompt, temperature: 0, top_k: null, max_new_tokens: MAX_NEW_TOKENS, use_kv_cache: true }, r.prompt);

  /** Run the fields' instruction, or `again` (a retry of an earlier run). */
  const generate = async (again?: RunInfo) => {
    if (!canGenerate && !(again && modelReady && !streaming)) return;
    const info: RunInfo = again ?? { instruction, input, prompt: formatPrompt(instruction, input), preset: selected };
    setRun(info);
    base.reset();
    const ok = await sft.run(
      { instruction: info.instruction, input: info.input, temperature: 0, max_new_tokens: MAX_NEW_TOKENS },
      info.prompt,
    );
    // One request at a time on the server, so the base model goes second.
    if (ok && compare && baseReady && fitsBase(info)) await runBase(info);
  };

  const toggleCompare = (on: boolean) => {
    setCompare(on);
    // Turned on after a run: fetch the base side for that same prompt.
    if (on && run && finished(state) && base.state.status === "idle" && !streaming && baseReady && fitsBase(run)) {
      void runBase(run);
    }
  };

  const stopAll = () => {
    sft.stop();
    base.stop();
  };

  const applyPreset = (p: InstructPreset) => {
    setInstruction(p.instruction);
    setInput(p.input);
  };

  const onFieldKey = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      void generate();
    }
  };

  const response = responseText(state);
  // The raw view follows the fields; the response belongs to it only while they match the run.
  const runMatchesFields = run !== null && run.instruction === instruction && run.input === input;
  const preset = run?.preset ?? null;
  const bookVerdict = preset && state.status === "done" ? response.trim() === preset.recorded.trim() : null;
  const showCompare = compare && run !== null && state.status !== "idle";
  const baseNote =
    base.state.status === "done" && base.state.done?.finish_reason === "length"
      ? `The base model ran to the ${MAX_NEW_TOKENS}-token limit: it was never trained to end a response with <|endoftext|>.`
      : null;

  const sftOutput =
    state.status === "streaming" && state.tokens.length === 0 ? (
      <p className="empty" role="status">
        {state.start ? "Reading the prompt…" : "Waiting for the model…"}
      </p>
    ) : state.status === "error" && state.tokens.length === 0 ? null : state.status === "stopped" && state.tokens.length === 0 ? (
      <p className="empty">Stopped before the model wrote anything.</p>
    ) : state.status === "done" && state.tokens.length === 0 ? (
      <p className="empty">The model ended its response straight away, without any text.</p>
    ) : (
      <TokenStream prompt="" tokens={state.tokens} streaming={state.status === "streaming"} heat={false} greedy />
    );

  const baseOutput = () => {
    if (!run) return null;
    if (!baseReady) return <p className="empty">The base model isn't loaded on the server.</p>;
    if (!fitsBase(run)) {
      return (
        <p className="empty">
          This prompt is longer than the base model's {MAX_BASE_PROMPT_CHARS.toLocaleString("en-US")}-character limit.
        </p>
      );
    }
    if (base.state.status === "idle") {
      return (
        <p className="empty" role="status">
          {state.status === "streaming" ? "Starts when the instruction-tuned response finishes…" : "Not run for this response."}
        </p>
      );
    }
    if (base.state.status === "streaming" && base.state.tokens.length === 0) {
      return (
        <p className="empty" role="status">
          Waiting for the model…
        </p>
      );
    }
    if (base.state.status === "error" && base.state.tokens.length === 0) return null;
    if (base.state.status === "stopped" && base.state.tokens.length === 0) {
      return <p className="empty">Stopped before the base model wrote anything.</p>;
    }
    return (
      <TokenStream prompt="" tokens={base.state.tokens} streaming={base.state.status === "streaming"} heat={false} greedy />
    );
  };

  return (
    <>
      <header className="tab-header">
        <h1>{tab.label}</h1>
        <p className="lede">{tab.lede}</p>
      </header>

      <div className="instruct">
        <section className="task-form" aria-label="Instruction">
          <div className="chips" role="group" aria-label="Examples from the chapter 7 test set">
            <span className="chips-label">Book check</span>
            {INSTRUCT_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                className="chip"
                aria-pressed={selected?.id === p.id}
                title={PRESET_SOURCE}
                onClick={() => applyPreset(p)}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="field">
            <label htmlFor={instructionId} className="field-label">
              Instruction
            </label>
            <textarea
              id={instructionId}
              className="input"
              value={instruction}
              maxLength={MAX_FIELD_CHARS}
              rows={2}
              placeholder="Tell the model what to do…"
              onChange={(e) => setInstruction(e.target.value)}
              onKeyDown={onFieldKey}
            />
          </div>

          <div className="field">
            <label htmlFor={inputId} className="field-label">
              Input <span className="field-optional">optional</span>
            </label>
            <textarea
              id={inputId}
              className="input"
              value={input}
              maxLength={MAX_FIELD_CHARS}
              rows={2}
              placeholder="Text for the instruction to work on, if it needs any"
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={onFieldKey}
            />
          </div>
          {selected && <p className="preset-source">{PRESET_SOURCE}.</p>}

          <div className="actions">
            {streaming ? (
              <button type="button" className="button-primary" onClick={stopAll}>
                Stop
              </button>
            ) : (
              <button
                type="button"
                className="button-primary"
                onClick={() => void generate()}
                disabled={!canGenerate}
                title="Ctrl+Enter"
              >
                Generate response
              </button>
            )}
            <p className="actions-note">Greedy decoding, up to {MAX_NEW_TOKENS} new tokens, as in the book's evaluation.</p>
          </div>
        </section>

        <div className="task-output">
          <section className="panel" aria-label="Response" aria-busy={streaming}>
            <div className="panel-bar">
              {state.metrics ? (
                <MetricsPill
                  metrics={state.metrics}
                  status={state.status}
                  finishReason={state.done?.finish_reason ?? null}
                  kvCache={state.start?.kv_cache ?? null}
                />
              ) : (
                <span className="panel-bar-title">Response</span>
              )}
              <div className="look-inside" role="group" aria-label="Look inside">
                <Switch
                  checked={showRaw}
                  onChange={setShowRaw}
                  label="Show raw prompt"
                  description="Show the exact template the model reads and which tokens count towards the training loss."
                />
                <Switch
                  checked={compare}
                  onChange={toggleCompare}
                  label="Compare with base GPT-2"
                  disabled={streaming || (!baseReady && !compare)}
                  description={
                    streaming
                      ? "Available when the current response finishes."
                      : !baseReady
                        ? "The base model isn't loaded on the server."
                        : "Send the same prompt to pretrained GPT-2 124M, which never saw instruction data."
                  }
                />
              </div>
            </div>

            {state.status === "idle" ? (
              <p className="empty">
                The response appears here. Pick an example from the chapter 7 test set or write your own instruction.
              </p>
            ) : (
              <>
                {showCompare ? (
                  <div className="compare">
                    <div className="compare-col">
                      <p className="compare-head">
                        Instruction-tuned <span>GPT-2 355M</span>
                      </p>
                      {sftOutput}
                    </div>
                    <div className="compare-col">
                      <div className="compare-head compare-head-row">
                        <p>
                          Base <span>GPT-2 124M, no instruction tuning</span>
                        </p>
                        {base.state.metrics && (
                          <MetricsPill
                            metrics={base.state.metrics}
                            status={base.state.status}
                            finishReason={null /* the note below the columns explains the ending */}
                            kvCache={null}
                          />
                        )}
                      </div>
                      {baseOutput()}
                      {base.state.status === "error" && base.state.error && (
                        <ErrorNotice
                          error={base.state.error}
                          {...(run && !streaming ? { onRetry: () => void runBase(run) } : {})}
                        />
                      )}
                    </div>
                  </div>
                ) : (
                  sftOutput
                )}

                {showCompare && baseNote && (
                  <p className="compare-note" role="status">
                    {baseNote}
                  </p>
                )}

                {bookVerdict !== null && preset && (
                  <div className="book-check" role="status">
                    <p className={bookVerdict ? "verdict verdict-ok" : "verdict verdict-warn"}>
                      <span className="verdict-icon" aria-hidden="true">
                        {bookVerdict ? "✓" : "≠"}
                      </span>
                      {bookVerdict
                        ? "Same response this model gave in the chapter 7 evaluation run."
                        : "Differs from the response recorded in the chapter 7 evaluation run."}
                    </p>
                    <p className="reference">
                      <span>Test-set answer</span> {preset.reference}
                    </p>
                  </div>
                )}

                {state.status === "error" && state.error && <ErrorNotice error={state.error} onRetry={() => void generate(run ?? undefined)} />}
              </>
            )}
          </section>

          {showRaw && (
            <div className="panel inspect-panel">
              <RawPrompt
                instruction={instruction}
                input={input}
                response={runMatchesFields && state.status !== "idle" ? response : null}
                promptTokens={runMatchesFields ? (state.start?.prompt_tokens ?? null) : null}
                responseTokens={runMatchesFields ? state.tokens.length : 0}
                stoppedEarly={runMatchesFields && finished(state) && state.done?.finish_reason !== "eos"}
              />
            </div>
          )}
        </div>
      </div>
    </>
  );
}
