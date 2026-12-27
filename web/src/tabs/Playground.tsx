import { useId, useState } from "react";

import { ErrorNotice, describeError } from "../components/ErrorNotice";
import { KvCacheControl } from "../components/KvCacheControl";
import { MetricsPill } from "../components/MetricsPill";
import { ProbabilityPreview } from "../components/ProbabilityPreview";
import { SamplingControls } from "../components/SamplingControls";
import { Switch } from "../components/Switch";
import { HeatLegend, TokenStream } from "../components/TokenStream";
import { useGeneration } from "../hooks/useGeneration";
import { useHealthContext, useModel } from "../hooks/useHealth";
import { useKvBenchmark } from "../hooks/useKvBenchmark";
import {
  DEFAULT_SETTINGS,
  PRESETS,
  type Preset,
  type SamplingSettings,
  matchesBook,
  sameSettings,
} from "./playgroundPresets";
import { tabFor } from "./tabs";

const MAX_NEW_TOKENS = 200; // api/schemas.py MAX_GENERATE_TOKENS
const MAX_PROMPT_CHARS = 2000; // api/schemas.py MAX_TEXT_CHARS

interface RunInfo {
  settings: SamplingSettings;
  /** The preset whose prompt and settings were used unchanged, if any. */
  preset: Preset | null;
}

export function Playground() {
  const tab = tabFor("playground");
  const promptId = useId();
  const health = useHealthContext();
  const model = useModel("base");
  const [prompt, setPrompt] = useState(PRESETS[0]?.prompt ?? "");
  const [settings, setSettings] = useState<SamplingSettings>(PRESETS[0]?.settings ?? DEFAULT_SETTINGS);
  const [useKvCache, setUseKvCache] = useState(true);
  const [heat, setHeat] = useState(false);
  const [run, setRun] = useState<RunInfo | null>(null);
  const generation = useGeneration("/api/generate/stream");
  const benchmark = useKvBenchmark(health.health?.device ?? null);
  const { state } = generation;

  const streaming = state.status === "streaming";
  const modelReady = health.phase === "up" && model?.loaded === true;
  const canGenerate = modelReady && prompt.trim().length > 0 && !streaming && !benchmark.running;
  const selected = PRESETS.find((p) => p.prompt === prompt && sameSettings(p.settings, settings)) ?? null;

  const generate = () => {
    if (!canGenerate) return;
    setRun({ settings, preset: selected });
    void generation.run(
      {
        prompt,
        temperature: settings.temperature,
        top_k: settings.topK,
        max_new_tokens: settings.maxNewTokens,
        seed: settings.temperature === 0 ? null : settings.seed,
        use_kv_cache: useKvCache,
      },
      prompt,
    );
  };

  const applyPreset = (preset: Preset) => {
    setPrompt(preset.prompt);
    setSettings(preset.settings);
  };

  const continuation = state.tokens.map((t) => t.token).join("");
  const bookPreset = run?.preset?.expected !== undefined ? run.preset : null;
  const bookVerdict = bookPreset && state.status === "done" ? matchesBook(bookPreset, continuation) : null;

  return (
    <>
      <header className="tab-header">
        <h1>{tab.label}</h1>
        <p className="lede">{tab.lede}</p>
      </header>

      <div className="playground">
        <section className="pg-prompt" aria-label="Prompt">
          <div className="chips" role="group" aria-label="Book examples">
            <span className="chips-label">Book check</span>
            {PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                className="chip"
                aria-pressed={selected?.id === p.id}
                title={p.source}
                onClick={() => applyPreset(p)}
              >
                {p.label}
              </button>
            ))}
          </div>

          <label htmlFor={promptId} className="sr-only">
            Prompt
          </label>
          <textarea
            id={promptId}
            className="input prompt-input"
            value={prompt}
            maxLength={MAX_PROMPT_CHARS}
            rows={3}
            placeholder="Write the start of some text…"
            spellCheck={false}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                e.preventDefault();
                generate();
              }
            }}
          />
          {selected && <p className="preset-source">{selected.source}.</p>}

          <div className="actions">
            {streaming ? (
              <button type="button" className="button-primary" onClick={generation.stop}>
                Stop
              </button>
            ) : (
              <button
                type="button"
                className="button-primary"
                onClick={generate}
                disabled={!canGenerate}
                title="Ctrl+Enter"
              >
                Generate
              </button>
            )}
            <KvCacheControl
              enabled={useKvCache}
              onEnabled={setUseKvCache}
              result={benchmark.result}
              phase={benchmark.phase}
              running={benchmark.running}
              busy={!modelReady || streaming}
              onMeasure={() => void benchmark.measure()}
              onCancel={benchmark.cancel}
            />
          </div>
          {benchmark.phase === "error" && benchmark.error && (
            <p className="inline-error" role="alert">
              Couldn't measure the speedup. {describeError(benchmark.error).title}
            </p>
          )}
        </section>

        <aside className="pg-side" aria-label="Sampling settings">
          <SamplingControls settings={settings} onChange={setSettings} maxTokensLimit={MAX_NEW_TOKENS} />
          <ProbabilityPreview temperature={settings.temperature} topK={settings.topK} />
        </aside>

        <section className="pg-output panel" aria-label="Output" aria-busy={streaming}>
          <div className="panel-bar">
            {state.metrics ? (
              <MetricsPill
                metrics={state.metrics}
                status={state.status}
                finishReason={state.done?.finish_reason ?? null}
                kvCache={state.start?.kv_cache ?? null}
              />
            ) : (
              <span className="panel-bar-title">Output</span>
            )}
            <Switch
              checked={heat}
              onChange={setHeat}
              label="Heat"
              description="Tint each generated token by how likely the model thought it was."
            />
          </div>

          {state.status === "idle" ? (
            <p className="empty">
              Output appears here one token at a time. Pick a book example or write your own start, then generate.
            </p>
          ) : (
            <>
              {state.status === "streaming" && state.tokens.length === 0 && (
                <p className="empty" role="status">
                  {state.start ? "Reading the prompt…" : "Waiting for the model…"}
                </p>
              )}
              {(state.tokens.length > 0 || state.status !== "streaming") && (
                <TokenStream
                  prompt={state.prompt}
                  tokens={state.tokens}
                  streaming={streaming}
                  heat={heat}
                  greedy={run?.settings.temperature === 0}
                />
              )}
              {heat && state.tokens.length > 0 && <HeatLegend />}
              {bookVerdict !== null && (
                <p className={bookVerdict ? "verdict verdict-ok" : "verdict verdict-warn"} role="status">
                  <span className="verdict-icon" aria-hidden="true">
                    {bookVerdict ? "✓" : "≠"}
                  </span>
                  {bookVerdict
                    ? "Matches the output printed in the book, token for token."
                    : "Differs from the output printed in the book."}
                </p>
              )}
              {state.status === "error" && state.error && <ErrorNotice error={state.error} onRetry={generate} />}
            </>
          )}
        </section>
      </div>
    </>
  );
}
