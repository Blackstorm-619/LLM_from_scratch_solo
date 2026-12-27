import { useEffect, useRef } from "react";

import { HealthBanner } from "./components/HealthBanner";
import { Sidebar } from "./components/Sidebar";
import { HealthContext, useHealthPolling } from "./hooks/useHealth";
import { useHashTab } from "./hooks/useHashTab";
import { useTheme } from "./hooks/useTheme";
import { Instruct } from "./tabs/Instruct";
import { Playground } from "./tabs/Playground";
import { SpamDetector } from "./tabs/SpamDetector";
import { tabFor } from "./tabs/tabs";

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
          {tab === "playground" && <Playground />}
          {tab === "instruct" && <Instruct />}
          {tab === "spam" && <SpamDetector />}
        </main>
      </div>
    </HealthContext.Provider>
  );
}
