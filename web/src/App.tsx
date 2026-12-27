import { useEffect, useMemo, useRef } from "react";

import { Credits } from "./components/Credits";
import { HealthBanner } from "./components/HealthBanner";
import { Sidebar } from "./components/Sidebar";
import { HealthContext, useHealthPolling } from "./hooks/useHealth";
import { useHashTab } from "./hooks/useHashTab";
import { SidebarContext, useSidebar } from "./hooks/useSidebar";
import { ThemeContext, useTheme } from "./hooks/useTheme";
import { Instruct } from "./tabs/Instruct";
import { Playground } from "./tabs/Playground";
import { SpamDetector } from "./tabs/SpamDetector";
import { tabFor } from "./tabs/tabs";

export function App() {
  const health = useHealthPolling();
  const [theme, setTheme] = useTheme();
  // Stable identity so the toggles don't re-render on every health poll.
  const themeState = useMemo<[typeof theme, typeof setTheme]>(
    () => [theme, setTheme],
    [theme, setTheme],
  );
  const sidebar = useSidebar();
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
      <ThemeContext.Provider value={themeState}>
        <SidebarContext.Provider value={sidebar}>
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
          <div className={sidebar.collapsed ? "shell is-collapsed" : "shell"}>
            <Sidebar tab={tab} onTab={setTab} collapsed={sidebar.collapsed} />
            <main id="main" className="workspace" ref={main} tabIndex={-1}>
              <HealthBanner />
              {tab === "playground" && <Playground />}
              {tab === "instruct" && <Instruct />}
              {tab === "spam" && <SpamDetector />}
              <footer className="site-footer">
                <Credits />
              </footer>
            </main>
          </div>
        </SidebarContext.Provider>
      </ThemeContext.Provider>
    </HealthContext.Provider>
  );
}
