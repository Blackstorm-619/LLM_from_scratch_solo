import { useId } from "react";

import type { SamplingSettings } from "../tabs/playgroundPresets";

interface Props {
  settings: SamplingSettings;
  onChange: (settings: SamplingSettings) => void;
  maxTokensLimit: number;
  disabled?: boolean;
}

interface SliderProps {
  label: string;
  value: number;
  display: string;
  min: number;
  max: number;
  step: number;
  hint: string;
  disabled: boolean;
  onChange: (value: number) => void;
}

function Slider({ label, value, display, min, max, step, hint, disabled, onChange }: SliderProps) {
  const id = useId();
  // The hint is shown under the slider and read with it.
  return (
    <div className="control">
      <div className="control-head">
        <label htmlFor={id}>{label}</label>
        <output htmlFor={id} className="control-value">
          {display}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        aria-describedby={`${id}-hint`}
        aria-valuetext={display}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <p id={`${id}-hint`} className="control-hint">
        {hint}
      </p>
    </div>
  );
}

/** Temperature, top-k, token limit and seed: the knobs of book section 5.3. */
export function SamplingControls({ settings, onChange, maxTokensLimit, disabled = false }: Props) {
  const seedId = useId();
  const set = (patch: Partial<SamplingSettings>) => onChange({ ...settings, ...patch });
  const greedy = settings.temperature === 0;

  return (
    <div className="controls">
      <Slider
        label="Temperature"
        value={settings.temperature}
        display={greedy ? "0, greedy" : settings.temperature.toFixed(2)}
        min={0}
        max={2}
        step={0.05}
        hint={greedy ? "Always picks the most likely token." : "Lower is safer, higher is more surprising."}
        disabled={disabled}
        onChange={(temperature) => set({ temperature: Math.round(temperature * 100) / 100 })}
      />
      <Slider
        label="Top-k"
        value={settings.topK ?? 0}
        display={settings.topK === null ? "off" : String(settings.topK)}
        min={0}
        max={200}
        step={1}
        hint={settings.topK === null ? "Every token in the vocabulary can be picked." : `Only the ${settings.topK} most likely tokens can be picked.`}
        disabled={disabled}
        onChange={(k) => set({ topK: k === 0 ? null : k })}
      />
      <Slider
        label="Max new tokens"
        value={settings.maxNewTokens}
        display={String(settings.maxNewTokens)}
        min={1}
        max={maxTokensLimit}
        step={1}
        hint="Generation also stops at end of text."
        disabled={disabled}
        onChange={(maxNewTokens) => set({ maxNewTokens })}
      />
      <div className="control">
        <div className="control-head">
          <label htmlFor={seedId}>Seed</label>
        </div>
        <input
          id={seedId}
          className="input seed-input"
          type="number"
          inputMode="numeric"
          min={0}
          max={4294967295}
          step={1}
          placeholder="random"
          value={settings.seed ?? ""}
          disabled={disabled || greedy}
          aria-describedby={`${seedId}-hint`}
          onChange={(e) => {
            const raw = e.target.value.trim();
            const n = Number(raw);
            set({ seed: raw === "" || !Number.isInteger(n) || n < 0 ? null : Math.min(n, 4294967295) });
          }}
        />
        <p id={`${seedId}-hint`} className="control-hint">
          {greedy ? "Greedy decoding doesn't use a seed." : "Same seed and settings give the same text."}
        </p>
      </div>
    </div>
  );
}
