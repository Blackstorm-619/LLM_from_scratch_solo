import { useEffect } from "react";

import { LENS_LAYERS, type SequenceInspector } from "../hooks/useSequenceInspector";
import { visiblePiece } from "../lib/sampling";
import { describeError } from "./ErrorNotice";
import { TopK } from "./TopK";

interface Props {
  inspector: SequenceInspector;
  /** Index of the generated token (0-based) whose prediction is shown. */
  index: number;
  /** The token that was actually generated at that step. */
  chosenId: number;
  layer: number;
  onLayer: (layer: number) => void;
}

/**
 * Logit lens for one generated token: what the model would have predicted if it
 * stopped after layer 1, 4, 8 or 12 (book section 4.6's final norm + output head).
 */
export function LensScrubber({ inspector, index, chosenId, layer, onLayer }: Props) {
  const { lens, promptLen, loadLens, ready } = inspector;

  useEffect(() => {
    if (ready) void loadLens();
  }, [ready, loadLens]);

  let body: React.ReactNode;
  if (!ready) {
    body = <p className="popover-note">Available when generation finishes.</p>;
  } else if (lens.status === "unavailable") {
    body = <p className="popover-note">{lens.reason}</p>;
  } else if (lens.status === "error") {
    body = <p className="popover-note">{describeError(lens.error).title}</p>;
  } else if (lens.status !== "ready" || promptLen === null) {
    body = <p className="popover-note">Reading the layers…</p>;
  } else {
    // The prediction for generated token i is made at the position just before it.
    const position = lens.data.positions[promptLen + index - 1];
    const steps = LENS_LAYERS.map((l) => ({ layer: l, top: position?.layers.find((x) => x.layer === l)?.top ?? [] }));
    const current = steps.find((s) => s.layer === layer) ?? steps[steps.length - 1];
    body = (
      <>
        <div className="lens-steps" role="radiogroup" aria-label="Layer">
          {steps.map((s) => {
            const top1 = s.top[0];
            const hit = top1?.id === chosenId;
            return (
              <button
                key={s.layer}
                type="button"
                role="radio"
                aria-checked={s.layer === layer}
                className={hit ? "lens-step is-hit" : "lens-step"}
                onClick={() => onLayer(s.layer)}
                title={hit ? "This layer already predicts the generated token" : undefined}
              >
                <span className="lens-layer">L{s.layer}</span>
                <span className="lens-top1">{top1 ? visiblePiece(top1.piece) : "–"}</span>
              </button>
            );
          })}
        </div>
        {current && current.top.length > 0 && <TopK candidates={current.top} chosenId={chosenId} />}
      </>
    );
  }

  return (
    <div className="lens">
      <p className="lens-title">
        Layer by layer <span className="popover-meta">↑↓ to scrub</span>
      </p>
      {body}
    </div>
  );
}
