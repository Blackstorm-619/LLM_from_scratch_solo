import type { TabDef } from "./tabs";

interface Props {
  tab: TabDef;
  /** What this tab will hold once it is built. */
  coming: string;
}

/** Temporary body for tabs whose workspace lands in a later phase. */
export function TabPlaceholder({ tab, coming }: Props) {
  return (
    <>
      <header className="tab-header">
        <h1>{tab.label}</h1>
        <p className="lede">{tab.lede}</p>
      </header>
      <div className="placeholder">
        <p>{coming}</p>
      </div>
    </>
  );
}
