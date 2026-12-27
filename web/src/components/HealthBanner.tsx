import { useHealthContext } from "../hooks/useHealth";
import { REPO_URL } from "./Credits";
import { splitDisplayName } from "./modelSpecs";

/** Shown above every tab when the API is unreachable or a model failed to load. */
export function HealthBanner() {
  const { phase, models, checking, retry } = useHealthContext();

  if (phase === "down") {
    return (
      <div className="banner banner-down" role="alert">
        <div className="banner-text">
          <p className="banner-title">The models are offline right now.</p>
          <p>
            Screenshots of each tab are in the{" "}
            <a href={`${REPO_URL}#readme`} target="_blank" rel="noreferrer">
              README
            </a>
            . This page checks again every few seconds.
          </p>
          <p className="banner-aside">
            Running it yourself? Start the API from the repository root with <code>python -m api</code>.
          </p>
        </div>
        <button type="button" className="button-quiet" onClick={retry} disabled={checking}>
          {checking ? "Checking…" : "Check now"}
        </button>
      </div>
    );
  }

  const missing = phase === "up" ? (models ?? []).filter((m) => !m.loaded) : [];
  if (missing.length === 0) return null;
  return (
    <div className="banner banner-warn" role="status">
      <div className="banner-text">
        <p className="banner-title">
          {missing.length === 1 ? "One model isn't loaded." : `${missing.length} models aren't loaded.`}
        </p>
        <ul>
          {missing.map((m) => (
            <li key={m.name}>
              {splitDisplayName(m.display_name)[0]}: {m.error ?? "unknown reason"}
            </li>
          ))}
        </ul>
        <p>The tabs that use {missing.length === 1 ? "it" : "them"} won't work until the server can load the file.</p>
      </div>
    </div>
  );
}
