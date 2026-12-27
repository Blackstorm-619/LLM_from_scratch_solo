import { useEffect, useId, useState } from "react";

import { ApiError } from "../api/client";
import type { AttentionResponse } from "../api/types";
import { formatPercent, visiblePiece } from "../lib/sampling";
import { describeError } from "./ErrorNotice";
import { Switch } from "./Switch";

interface Props {
  load: (layer: number, head: number | null) => Promise<AttentionResponse>;
  numLayers?: number;
  numHeads?: number;
}

const GRID_PX = 300;

/** Largest weight in row `i` (its causal part), optionally ignoring the first token. */
function rowMax(row: number[] | undefined, i: number, skipFirst: boolean): number {
  const part = (row ?? []).slice(skipFirst && i > 0 ? 1 : 0, i + 1);
  return Math.max(...part, 1e-9);
}

/**
 * Causal self-attention of one layer: hover a token (or a grid row) to see how
 * strongly it attends to each earlier token. Each row is shaded relative to its
 * own strongest weight.
 */
export function AttentionPanel({ load, numLayers = 12, numHeads = 12 }: Props) {
  const layerId = useId();
  const headId = useId();
  const [layer, setLayer] = useState(numLayers);
  const [head, setHead] = useState<number | null>(null);
  const [data, setData] = useState<AttentionResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [row, setRow] = useState<number | null>(null);
  const [col, setCol] = useState<number | null>(null);
  const [skipFirst, setSkipFirst] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let live = true;
    setError(null);
    setLoading(true);
    load(layer, head).then(
      (res) => {
        if (!live) return;
        setLoading(false);
        setData(res);
        setRow((r) => (r === null ? res.tokens.length - 1 : Math.min(r, res.tokens.length - 1)));
      },
      (err: unknown) => {
        if (live && !(err instanceof DOMException && err.name === "AbortError")) {
          setLoading(false);
          setError(err instanceof ApiError ? err : new ApiError(0, "client_error", String(err)));
        }
      },
    );
    return () => {
      live = false;
    };
  }, [load, layer, head]);

  const n = data?.tokens.length ?? 0;
  const cell = n > 0 ? Math.max(2, Math.min(14, Math.floor(GRID_PX / n))) : 0;
  const weights = row === null ? undefined : data?.weights[row];
  const max = row === null ? 1 : rowMax(weights, row, skipFirst);
  const strongest = weights ? weights.indexOf(Math.max(...weights)) : -1;
  const hovered = row !== null && col !== null && col <= row ? data?.weights[row]?.[col] : undefined;

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (!n) return;
    const next =
      e.key === "ArrowRight" ? Math.min((row ?? -1) + 1, n - 1)
      : e.key === "ArrowLeft" ? Math.max((row ?? n) - 1, 0)
      : null;
    if (next !== null) {
      e.preventDefault();
      setRow(next);
      setCol(null);
    }
  };

  return (
    <section className="attention" aria-label="Self-attention">
      <div className="attention-head">
        <p className="attention-title">
          Self-attention{" "}
          {loading && data && (
            <span className="attention-loading" role="status">
              Updating…
            </span>
          )}
        </p>
        <label htmlFor={layerId}>Layer</label>
        <select id={layerId} className="input select" value={layer} onChange={(e) => setLayer(Number(e.target.value))}>
          {Array.from({ length: numLayers }, (_, i) => i + 1).map((l) => (
            <option key={l} value={l}>
              {l}
            </option>
          ))}
        </select>
        <label htmlFor={headId}>Head</label>
        <select
          id={headId}
          className="input select"
          value={head ?? 0}
          onChange={(e) => setHead(Number(e.target.value) || null)}
        >
          <option value={0}>All, averaged</option>
          {Array.from({ length: numHeads }, (_, i) => i + 1).map((h) => (
            <option key={h} value={h}>
              {h}
            </option>
          ))}
        </select>
        <Switch
          checked={skipFirst}
          onChange={setSkipFirst}
          label="Scale without first token"
          description="The first token soaks up most attention in many heads. Scale the shading by the strongest other weight so the rest becomes visible (the first token is then shown at full strength)."
        />
      </div>

      {error ? (
        <p className="inline-error">{describeError(error).title} {error.code === "client_error" ? error.message : ""}</p>
      ) : !data ? (
        <p className="neighbors-note" role="status">
          Computing attention weights…
        </p>
      ) : (
        <div className="attention-body">
          <p
            className="attention-text"
            tabIndex={0}
            onKeyDown={onKeyDown}
            aria-label="Tokens. Use the left and right arrow keys to choose which token's attention to show."
          >
            {data.tokens.map((t, j) => {
              const w = weights?.[j] ?? 0;
              const after = row !== null && j > row;
              return (
                <span
                  key={j}
                  className={[
                    "att-tok",
                    j === row ? "is-query" : after ? "is-future" : "",
                    // A newline-only token would be an invisible target: CSS marks it.
                    t.piece.includes("\n") && t.piece.trim() === "" ? "is-newline" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  style={after || row === null ? undefined : { backgroundColor: `color-mix(in srgb, var(--accent) ${Math.round(Math.min(1, w / max) * 60)}%, transparent)` }}
                  onMouseEnter={() => {
                    setRow(j);
                    setCol(null);
                  }}
                  title={row !== null && !after ? `${formatPercent(w)} of the attention of the outlined token` : undefined}
                >
                  {t.piece}
                </span>
              );
            })}
          </p>

          <div className="attention-grid-wrap">
            <svg
              width={n * cell}
              height={n * cell}
              viewBox={`0 0 ${n * cell} ${n * cell}`}
              role="img"
              aria-label={`Attention grid, ${n} by ${n} tokens, lower triangle: each row attends only to itself and earlier tokens`}
              onMouseLeave={() => setCol(null)}
            >
              {data.weights.map((r, i) => {
                const m = rowMax(r, i, skipFirst);
                return r.slice(0, i + 1).map((w, j) => (
                  <rect
                    key={`${i}-${j}`}
                    x={j * cell}
                    y={i * cell}
                    width={cell}
                    height={cell}
                    className={i === row ? "att-cell is-row" : "att-cell"}
                    style={{ fillOpacity: Math.max(0.04, Math.min(1, w / m)) }}
                    onMouseEnter={() => {
                      setRow(i);
                      setCol(j);
                    }}
                  />
                ));
              })}
              {row !== null && (
                <rect x={0} y={row * cell} width={(row + 1) * cell} height={cell} className="att-row-outline" />
              )}
            </svg>
            <p className="attention-readout" aria-live="polite">
              {row === null ? null : hovered !== undefined && col !== null ? (
                <>
                  <code className="piece">{visiblePiece(data.tokens[row]?.piece ?? "")}</code> →{" "}
                  <code className="piece">{visiblePiece(data.tokens[col]?.piece ?? "")}</code> {formatPercent(hovered)}
                </>
              ) : (
                <>
                  <code className="piece">{visiblePiece(data.tokens[row]?.piece ?? "")}</code> attends most to{" "}
                  <code className="piece">{visiblePiece(data.tokens[strongest]?.piece ?? "")}</code>{" "}
                  {formatPercent(weights?.[strongest] ?? 0)}
                </>
              )}
            </p>
          </div>
        </div>
      )}
      <p className="attention-note">
        Each token can only look back (the causal mask of section 3.5.1), so the grid is a lower triangle. Rows are
        shaded relative to their strongest weight. Many heads put most of their attention on the first token.
      </p>
    </section>
  );
}
