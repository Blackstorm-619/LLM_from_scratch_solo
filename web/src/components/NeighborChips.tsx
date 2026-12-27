import { useEffect, useState } from "react";

import { ApiError } from "../api/client";
import type { NeighborsResponse, TokenOut } from "../api/types";
import { visiblePiece } from "../lib/sampling";
import { describeError } from "./ErrorNotice";

interface Props {
  token: TokenOut;
  fetchNeighbors: (tokenId: number) => Promise<NeighborsResponse>;
  onClose: () => void;
}

/**
 * Tokens whose input embeddings are closest to the clicked one (cosine similarity
 * over the 50,257 x 768 token embedding table). Clicking a neighbour explores from it.
 */
export function NeighborChips({ token, fetchNeighbors, onClose }: Props) {
  const [query, setQuery] = useState<TokenOut>(token);
  const [data, setData] = useState<NeighborsResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  useEffect(() => setQuery(token), [token]);

  useEffect(() => {
    let live = true;
    setData(null);
    setError(null);
    fetchNeighbors(query.id).then(
      (res) => live && setData(res),
      (err: unknown) => {
        if (live && !(err instanceof DOMException && err.name === "AbortError")) {
          setError(err instanceof ApiError ? err : new ApiError(0, "client_error", String(err)));
        }
      },
    );
    return () => {
      live = false;
    };
  }, [query.id, fetchNeighbors]);

  return (
    <div className="neighbors" role="region" aria-label="Similar tokens">
      <div className="neighbors-head">
        <p>
          Closest to <code className="piece">{visiblePiece(query.piece)}</code> in the embedding table
        </p>
        <button type="button" className="icon-button" onClick={onClose} aria-label="Close similar tokens">
          ×
        </button>
      </div>
      {error ? (
        <p className="inline-error">{describeError(error).title}</p>
      ) : !data ? (
        <p className="neighbors-note" role="status">
          Comparing against all 50,257 tokens…
        </p>
      ) : (
        <ul className="neighbor-list">
          {data.neighbors.map((n) => (
            <li key={n.id}>
              <button
                type="button"
                className="chip neighbor"
                title={`Cosine similarity ${n.similarity.toFixed(3)}. Click to explore from this token.`}
                onClick={() => setQuery({ id: n.id, piece: n.piece })}
              >
                <code>{visiblePiece(n.piece)}</code>
                <span className="neighbor-sim">{n.similarity.toFixed(2)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
