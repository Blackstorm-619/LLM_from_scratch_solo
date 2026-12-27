import type { ModelInfo } from "../api/types";
import { type HealthState, useHealthContext } from "../hooks/useHealth";
import type { TabId } from "../hooks/useHashTab";
import { ROLE_COUNT, TABS, tabFor } from "../tabs/tabs";
import { Credits } from "./Credits";
import { SIDEBAR_ID, SidebarToggle } from "./SidebarToggle";
import { Wordmark } from "./Wordmark";
import { modelSpecs, splitDisplayName } from "./modelSpecs";

interface Props {
  tab: TabId;
  onTab: (tab: TabId) => void;
  /** Hidden: kept out of the tab order and the accessibility tree. */
  collapsed: boolean;
}

type Tone = "ok" | "warn" | "down" | "pending";

function status(h: HealthState): { tone: Tone; text: string } {
  if (h.phase === "connecting") return { tone: "pending", text: "Connecting to the API" };
  if (h.phase === "down" || !h.health) return { tone: "down", text: "API unreachable" };
  const loaded = h.health.models_loaded.length;
  if (h.health.status === "degraded") {
    return { tone: "warn", text: `API connected, ${loaded} of ${ROLE_COUNT} models loaded` };
  }
  return { tone: "ok", text: "API connected" };
}

function ModelCard({ model, device }: { model: ModelInfo; device: string | null }) {
  const [name, detail] = splitDisplayName(model.display_name);
  if (!model.loaded) {
    return (
      <div className="model-card">
        <p className="model-name">{name}</p>
        <p className="model-missing">Not loaded: {model.error ?? "unknown reason"}</p>
      </div>
    );
  }
  return (
    <div className="model-card">
      <p className="model-name">{name}</p>
      {detail && <p className="model-detail">{detail}</p>}
      <dl className="specs">
        {modelSpecs(model, device).map((spec) => (
          <div key={spec.label} className="spec">
            <dt>{spec.label}</dt>
            <dd title={spec.note}>
              {spec.value}
              {spec.note && <span className="sr-only">. {spec.note}</span>}
            </dd>
            {spec.detail && <dd className="spec-note">{spec.detail}</dd>}
          </div>
        ))}
      </dl>
    </div>
  );
}

export function Sidebar({ tab, onTab, collapsed }: Props) {
  const health = useHealthContext();
  const { tone, text } = status(health);
  const active = tabFor(tab);
  const model = health.models?.find((m) => m.name === active.role) ?? null;

  return (
    <aside id={SIDEBAR_ID} className="sidebar" inert={collapsed}>
      <div className="sidebar-brand">
        <Wordmark />
        <SidebarToggle action="hide" />
      </div>

      <nav className="nav" aria-label="Demos">
        {TABS.map((t) => (
          <a
            key={t.id}
            href={`#/${t.id}`}
            className="nav-item"
            aria-current={t.id === tab ? "page" : undefined}
            onClick={(e) => {
              e.preventDefault();
              onTab(t.id);
            }}
          >
            {t.label}
          </a>
        ))}
      </nav>

      <section className="status" aria-label="Model status">
        <p className="status-line" role="status">
          <span className={`dot dot-${tone}`} aria-hidden="true" />
          {text}
        </p>
        {model && <ModelCard model={model} device={health.health?.device ?? null} />}
      </section>

      <Credits />
    </aside>
  );
}
