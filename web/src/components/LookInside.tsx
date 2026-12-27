import { type ReactNode, useId } from "react";

export type LookInsideIcon = "heat" | "compare" | "attention" | "replay" | "raw";

export interface LookInsideItem {
  label: string;
  /** One short line, always visible under the label. */
  summary: string;
  /** Longer explanation or the reason it's unavailable, for the tooltip and assistive tech. */
  description?: string;
  icon: LookInsideIcon;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}

const ICONS: Record<LookInsideIcon, ReactNode> = {
  // Three swatches, faint to strong: the heat scale.
  heat: (
    <>
      <rect x="1.5" y="5" width="4" height="6" rx="1" fill="currentColor" opacity="0.3" />
      <rect x="6" y="5" width="4" height="6" rx="1" fill="currentColor" opacity="0.6" />
      <rect x="10.5" y="5" width="4" height="6" rx="1" fill="currentColor" />
    </>
  ),
  // Two columns side by side.
  compare: (
    <>
      <rect x="1.75" y="2.75" width="5.5" height="10.5" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
      <rect x="8.75" y="2.75" width="5.5" height="10.5" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
    </>
  ),
  // One token looking back at earlier ones.
  attention: (
    <>
      <path d="M13.5 12C11 6 6 4.5 2.5 12M13.5 12C11.5 8.5 9.5 8 8 12" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
      <circle cx="13.5" cy="12" r="1.5" fill="currentColor" />
    </>
  ),
  // Step forward.
  replay: (
    <>
      <path d="M3 3.5v9l7-4.5-7-4.5Z" fill="currentColor" />
      <path d="M12.5 3.5v9" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </>
  ),
  // The template around the text.
  raw: (
    <path d="M5.5 3H4a1.5 1.5 0 0 0-1.5 1.5v7A1.5 1.5 0 0 0 4 13h1.5M10.5 3H12a1.5 1.5 0 0 1 1.5 1.5v7A1.5 1.5 0 0 1 12 13h-1.5M6 8h4" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
  ),
};

function Item({ item }: { item: LookInsideItem }) {
  const id = useId();
  return (
    <button
      type="button"
      role="switch"
      className="look-item"
      aria-checked={item.checked}
      aria-label={item.label}
      aria-describedby={`${id}-summary`}
      disabled={item.disabled}
      title={item.description}
      onClick={() => item.onChange(!item.checked)}
    >
      <svg className="look-icon" viewBox="0 0 16 16" width="16" height="16" fill="none" aria-hidden="true">
        {ICONS[item.icon]}
      </svg>
      <span className="look-text">
        <span className="look-label">{item.label}</span>
        <span id={`${id}-summary`} className="look-summary">
          {item.summary}
          {item.description && <span className="sr-only">. {item.description}</span>}
        </span>
      </span>
    </button>
  );
}

/** The glass-box views of a tab, as a row of labelled on/off buttons above the output. */
export function LookInside({ items, hint }: { items: LookInsideItem[]; hint?: ReactNode }) {
  return (
    <div className="look-inside">
      <div className="look-items" role="group" aria-label="Look inside">
        {items.map((item) => (
          <Item key={item.label} item={item} />
        ))}
      </div>
      {hint && <p className="look-hint">{hint}</p>}
    </div>
  );
}
