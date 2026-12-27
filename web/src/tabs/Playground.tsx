import { useId, useState } from "react";

import type { TokenOut } from "../api/types";
import { AttentionPanel } from "../components/AttentionPanel";
import { ErrorNotice, describeError } from "../components/ErrorNotice";
import { KvCacheControl } from "../components/KvCacheControl";
import { LensScrubber } from "../components/LensScrubber";
import { LookInside } from "../components/LookInside";
import { MetricsPill } from "../components/MetricsPill";
import { NeighborChips } from "../components/NeighborChips";
import { ProbabilityPreview } from "../components/ProbabilityPreview";
import { ReplayPanel } from "../components/ReplayPanel";
import { SamplingControls } from "../components/SamplingControls";
import { TabHeader } from "../components/TabHeader";
import { HeatLegend, TokenStream } from "../components/TokenStream";
import { type GenerationState, useGeneration } from "../hooks/useGeneration";
import { useHealthContext, useModel } from "../hooks/useHealth";
import { useKvBenchmark } from "../hooks/useKvBenchmark";
import { LENS_LAYERS, type SequenceInspector, useSequenceInspector } from "../hooks/useSequenceInspector";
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
const PATH = "/api/generate/stream";

interface RunInfo {
  settings: SamplingSettings;
  /** The preset whose prompt and settings were used unchanged, if any. */
  preset: Preset | null;
}

type StreamId = "main" | "greedy";

function finished(state: GenerationState): boolean {
  return state.status === "done" || state.status === "stopped";
}

/** Index of the first token where two outputs differ; null if identical. */
function divergence(a: GenerationState, b: GenerationState): number | null {
  const n = Math.min(a.tokens.length, b.tokens.length);
  for (let i = 0; i < n; i++) if (a.tokens[i]?.id !== b.tokens[i]?.id) return i;
  return a.tokens.length === b.tokens.length ? null : n;
}

function describeSettings(s: SamplingSettings): string {
  if (s.temperature === 0) return "temperature 0";
  const parts = [`temperature ${s.temperature}`];
  if (s.topK !== null) parts.push(`top-k ${s.topK}`);
  if (s.seed !== null) parts.push(`seed ${s.seed}`);
  return parts.join(", ");
}

export function Playground() {
  const tab = tabFor("playground");
  const promptId = useId();
  const health = useHealthContext();
  const model = useModel("base");
  const [prompt, setPrompt] = useState(PRESETS[0]?.prompt ?? "");
  const [settings, setSettings] = useState<SamplingSettings>(PRESETS[0]?.settings ?? DEFAULT_SETTINGS);
  const [useKvCache, setUseKvCache] = useState(true);
  const [run, setRun] = useState<RunInfo | null>(null);

  // Look-inside views. Heat is on from the start: the first result shows what the colours mean.
  const [heat, setHeat] = useState(true);
  const [compare, setCompare] = useState(false);
  const [attention, setAttention] = useState(false);
  const [replay, setReplay] = useState(false);
  const [lensLayer, setLensLayer] = useState<number>(12);
  const [neighborOf, setNeighborOf] = useState<{ stream: StreamId; token: TokenOut; index: number } | null>(null);
  const [replayStep, setReplayStep] = useState(1);
  const [playing, setPlaying] = useState(false);

  const main = useGeneration(PATH);
  const greedy = useGeneration(PATH);
  const benchmark = useKvBenchmark(health.health?.device ?? null);
  const mainInspector = useSequenceInspector(main.state.prompt, main.state.tokens, finished(main.state));
  const greedyInspector = useSequenceInspector(greedy.state.prompt, greedy.state.tokens, finished(greedy.state));
  const { state } = main;

  const streaming = state.status === "streaming" || greedy.state.status === "streaming";
  const modelReady = health.phase === "up" && model?.loaded === true;
  const canGenerate = modelReady && prompt.trim().length > 0 && !streaming && !benchmark.running;
  const selected = PRESETS.find((p) => p.prompt === prompt && sameSettings(p.settings, settings)) ?? null;
  const sampledRun = run !== null && run.settings.temperature > 0;
  const showCompare = compare && sampledRun && greedy.state.status !== "idle";

  const greedyBody = (r: RunInfo, text: string) => ({
    prompt: text,
    temperature: 0,
    top_k: null,
    max_new_tokens: r.settings.maxNewTokens,
    use_kv_cache: useKvCache,
  });

  const generate = async () => {
    if (!canGenerate) return;
    const info: RunInfo = { settings, preset: selected };
    setRun(info);
    setNeighborOf(null);
    setReplayStep(1);
    setPlaying(false);
    greedy.reset();
    const ok = await main.run(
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
    // The model serves one request at a time, so the greedy run goes second.
    if (ok && compare && settings.temperature > 0) await greedy.run(greedyBody(info, prompt), prompt);
  };

  const toggleCompare = (on: boolean) => {
    setCompare(on);
    // Turning it on after a sampled run: fetch the greedy side for that same run.
    if (on && run && sampledRun && finished(state) && greedy.state.status === "idle" && !streaming) {
      void greedy.run(greedyBody(run, state.prompt), state.prompt);
    }
  };

  const stopAll = () => {
    main.stop();
    greedy.stop();
  };

  const applyPreset = (preset: Preset) => {
    setPrompt(preset.prompt);
    setSettings(preset.settings);
  };

  const scrubLens = (key: string): boolean => {
    const i = LENS_LAYERS.indexOf(lensLayer as (typeof LENS_LAYERS)[number]);
    if (key === "ArrowUp" && i < LENS_LAYERS.length - 1) setLensLayer(LENS_LAYERS[i + 1] ?? lensLayer);
    else if (key === "ArrowDown" && i > 0) setLensLayer(LENS_LAYERS[i - 1] ?? lensLayer);
    else return key === "ArrowUp" || key === "ArrowDown";
    return true;
  };

  const continuation = state.tokens.map((t) => t.token).join("");
  const bookPreset = run?.preset?.expected !== undefined ? run.preset : null;
  const bookVerdict = bookPreset && state.status === "done" ? matchesBook(bookPreset, continuation) : null;
  const divergeAt = showCompare && finished(greedy.state) ? divergence(greedy.state, state) : null;
  const replayOn = replay && finished(state) && state.tokens.length > 0;

  const streamFor = (id: StreamId, gen: GenerationState, inspector: SequenceInspector, isGreedy: boolean) => (
    <TokenStream
      prompt={gen.prompt}
      tokens={gen.tokens}
      streaming={gen.status === "streaming"}
      heat={heat}
      greedy={isGreedy}
      renderDetail={(i) => {
        const token = gen.tokens[i];
        return token ? (
          <LensScrubber inspector={inspector} index={i} chosenId={token.id} layer={lensLayer} onLayer={setLensLayer} />
        ) : null;
      }}
      onExtraKey={scrubLens}
      {...(finished(gen)
        ? {
            onTokenClick: (i: number) => {
              const t = gen.tokens[i];
              if (t) setNeighborOf({ stream: id, index: i, token: { id: t.id, piece: t.token } });
            },
          }
        : {})}
      markedIndex={neighborOf?.stream === id ? neighborOf.index : null}
      divergeAt={showCompare && divergeAt !== null ? divergeAt : null}
      visibleCount={id === "main" && replayOn ? replayStep : null}
    />
  );

  return (
    <>
      <TabHeader tab={tab} />

      <div className="playground">
        <div className="pg-main">
          <section className="composer" aria-label="Prompt">
            <label htmlFor={promptId} className="sr-only">
              Prompt
            </label>
            <textarea
              id={promptId}
              className="composer-input prompt-input"
              value={prompt}
              maxLength={MAX_PROMPT_CHARS}
              rows={3}
              placeholder="Write the start of some text…"
              spellCheck={false}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                  e.preventDefault();
                  void generate();
                }
              }}
            />
            {selected && <p className="composer-note">{selected.source}.</p>}
            <div className="composer-footer">
              <div className="chips" role="group" aria-label="Book examples">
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
              <div className="composer-actions">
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
                    Generate
                  </button>
                )}
              </div>
            </div>
          </section>
          {benchmark.phase === "error" && benchmark.error && (
            <p className="inline-error" role="alert">
              Couldn't measure the speedup. {describeError(benchmark.error).title}
            </p>
          )}

          <section className="output" aria-label="Output" aria-busy={streaming}>
            <h2 className="sr-only">Output</h2>
            <LookInside
              items={[
                {
                  label: "Heat",
                  icon: "heat",
                  summary: "Colour by probability",
                  description: "Tint each generated token by how likely the model thought it was.",
                  checked: heat,
                  onChange: setHeat,
                },
                {
                  label: "Compare greedy",
                  icon: "compare",
                  summary: "Sampled vs. top pick",
                  description: streaming
                    ? "Available when the current generation finishes."
                    : settings.temperature === 0
                      ? "Set the temperature above 0 to compare sampling with greedy decoding."
                      : "Show the greedy (temperature 0) output beside the sampled one and mark where they part ways.",
                  checked: compare,
                  disabled: streaming || (settings.temperature === 0 && !compare),
                  onChange: toggleCompare,
                },
                {
                  label: "Attention",
                  icon: "attention",
                  summary: "Where each token looks",
                  description: "Show which earlier tokens each token attends to.",
                  checked: attention,
                  onChange: setAttention,
                },
                {
                  label: "Replay",
                  icon: "replay",
                  summary: "One token at a time",
                  description: "Step through the generation one token at a time and watch the KV cache grow.",
                  checked: replay,
                  onChange: (on) => {
                    setReplay(on);
                    setPlaying(false);
                    setReplayStep(1);
                  },
                },
              ]}
              hint="Tap or hover any generated token to see what the model considered, layer by layer."
            />

            {state.status === "idle" ? (
              <p className="empty">The continuation appears here, one token at a time.</p>
            ) : (
              <div className="output-body">
                {state.status === "streaming" && state.tokens.length === 0 && (
                  <p className="empty" role="status">
                    {state.start ? "Reading the prompt…" : "Waiting for the model…"}
                  </p>
                )}

                {showCompare ? (
                  <div className="compare">
                    <div className="compare-col">
                      <p className="compare-head">
                        Greedy <span>temperature 0</span>
                      </p>
                      {greedy.state.status === "streaming" && greedy.state.tokens.length === 0 ? (
                        <p className="empty" role="status">
                          Waiting for the sampled run to finish…
                        </p>
                      ) : (
                        streamFor("greedy", greedy.state, greedyInspector, true)
                      )}
                      {greedy.state.status === "error" && greedy.state.error && <ErrorNotice error={greedy.state.error} />}
                    </div>
                    <div className="compare-col">
                      <p className="compare-head">
                        Sampled <span>{run ? describeSettings(run.settings) : ""}</span>
                      </p>
                      {streamFor("main", state, mainInspector, false)}
                    </div>
                  </div>
                ) : (
                  (state.tokens.length > 0 || state.status !== "streaming") &&
                  streamFor("main", state, mainInspector, run?.settings.temperature === 0)
                )}

                {state.metrics && (
                  <MetricsPill
                    metrics={state.metrics}
                    status={state.status}
                    finishReason={state.done?.finish_reason ?? null}
                    kvCache={state.start?.kv_cache ?? null}
                  />
                )}

                {showCompare && finished(greedy.state) && finished(state) && (
                  <p className="compare-note" role="status">
                    {divergeAt === null
                      ? "Identical: sampling picked the most likely token at every step."
                      : divergeAt === 0
                        ? "They differ from the very first token."
                        : `Same for the first ${divergeAt} ${divergeAt === 1 ? "token" : "tokens"}, then sampling takes a different path (marked).`}
                  </p>
                )}

                {heat && state.tokens.length > 0 && <HeatLegend />}

                {neighborOf && (
                  <NeighborChips token={neighborOf.token} fetchNeighbors={mainInspector.neighbors} onClose={() => setNeighborOf(null)} />
                )}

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
                {state.status === "error" && state.error && <ErrorNotice error={state.error} onRetry={() => void generate()} />}
              </div>
            )}
          </section>

          {replay && (
            <div className="inspect">
              {replayOn ? (
                <ReplayPanel
                  tokens={state.tokens}
                  promptTokens={state.start?.prompt_tokens ?? 0}
                  kvCache={state.start?.kv_cache ?? true}
                  step={Math.min(replayStep, state.tokens.length)}
                  onStep={setReplayStep}
                  playing={playing}
                  onPlaying={setPlaying}
                />
              ) : (
                <p className="empty">The replay is ready when a generation finishes.</p>
              )}
            </div>
          )}

          {attention && (
            <div className="inspect">
              {mainInspector.ready ? (
                <AttentionPanel load={mainInspector.loadAttention} />
              ) : (
                <p className="empty">Attention is shown when a generation finishes.</p>
              )}
            </div>
          )}
        </div>

        <aside className="pg-side" aria-label="Sampling settings">
          <SamplingControls settings={settings} onChange={setSettings} maxTokensLimit={MAX_NEW_TOKENS} />
          <details className="disclosure">
            <summary>What these settings do</summary>
            <ProbabilityPreview temperature={settings.temperature} topK={settings.topK} />
          </details>
        </aside>
      </div>
    </>
  );
}
