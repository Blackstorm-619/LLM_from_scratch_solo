import { useEffect, useRef } from "react";

import { HealthBanner } from "./components/HealthBanner";
import { Sidebar } from "./components/Sidebar";
import { HealthContext, useHealthPolling } from "./hooks/useHealth";
import { type TabId, useHashTab } from "./hooks/useHashTab";
import { useTheme } from "./hooks/useTheme";
import { Playground } from "./tabs/Playground";
import { TabPlaceholder } from "./tabs/TabPlaceholder";
import { tabFor } from "./tabs/tabs";

const COMING: Record<Exclude<TabId, "playground">, string> = {
  instruct: "Instruction and input fields, raw prompt view and base-model comparison arrive in M5.4.",
  spam: "Message box, example messages and the verdict card arrive in M5.4.",
};

export function App() {
  const health = useHealthPolling();
  const [theme, setTheme] = useTheme();
  const [tab, setTab] = useHashTab();
  const active = tabFor(tab);
  const main = useRef<HTMLElement>(null);
  const shownTab = useRef(tab);

  useEffect(() => {
    document.title = `${active.label} – GPT-2 from scratch`;
    // Move focus to the new tab's content for keyboard and screen-reader users,
    // but only when the tab actually changed (not on first load).
    if (shownTab.current !== tab) {
      shownTab.current = tab;
      main.current?.focus();
    }
  }, [active, tab]);

  return (
    <HealthContext.Provider value={health}>
      <a
        className="skip-link"
        href="#main"
        onClick={(e) => {
          e.preventDefault(); // keep the tab's hash in the URL
          main.current?.focus();
        }}
      >
        Skip to content
      </a>
      <div className="shell">
        <Sidebar tab={tab} onTab={setTab} theme={theme} onTheme={setTheme} />
        <main id="main" className="workspace" ref={main} tabIndex={-1}>
          <HealthBanner />
          {tab === "playground" ? (
            <Playground />
          ) : (
            <TabPlaceholder key={tab} tab={active} coming={COMING[tab]} />
          )}
        </main>
      </div>
    </HealthContext.Provider>
  );
}
