import type { ApiError } from "../api/client";

/** A failed request, in plain words: what happened and what to do about it. */
export function describeError(error: ApiError): { title: string; hint: string | null } {
  switch (error.code) {
    case "unreachable":
      return { title: "Lost connection to the API.", hint: "Check that python -m api is still running, then try again." };
    case "model_busy":
      return { title: "The model is busy with another request.", hint: "Try again in a few seconds." };
    case "model_unavailable":
      return { title: "This model isn't loaded on the server.", hint: "Check the server log for the missing file." };
    case "prompt_too_long":
      return { title: "The prompt is too long.", hint: error.message };
    case "validation_error":
      return { title: "The server rejected these settings.", hint: error.message };
    case "generation_failed":
      return { title: "Generation failed on the server.", hint: "Details are in the server log." };
    default:
      return { title: error.message || "Something went wrong.", hint: null };
  }
}

export function ErrorNotice({ error, onRetry }: { error: ApiError; onRetry?: () => void }) {
  const { title, hint } = describeError(error);
  return (
    <div className="notice notice-error" role="alert">
      <div>
        <p className="notice-title">{title}</p>
        {hint && <p>{hint}</p>}
      </div>
      {onRetry && (
        <button type="button" className="button-quiet" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}
