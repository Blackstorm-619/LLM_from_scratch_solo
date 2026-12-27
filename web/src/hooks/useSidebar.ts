import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

const KEY = "sidebar";
/** Below this width the sidebar is a header bar and never collapses (matches app.css). */
const NARROW = "(max-width: 820px)";

export interface SidebarState {
  /** The sidebar is hidden (never true on narrow screens). */
  collapsed: boolean;
  /** Narrow screen: the sidebar is a header bar and the toggle is hidden. */
  narrow: boolean;
  setCollapsed: (collapsed: boolean) => void;
}

/**
 * Provided by App. The no-op default is deliberate: tab tests render a tab
 * (and so its header) without App, where the sidebar simply stays open.
 */
export const SidebarContext = createContext<SidebarState>({ collapsed: false, narrow: false, setCollapsed: () => {} });

export function useSidebarContext(): SidebarState {
  return useContext(SidebarContext);
}

function saved(): boolean {
  try {
    return localStorage.getItem(KEY) === "collapsed";
  } catch {
    return false;
  }
}

function matchesNarrow(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia(NARROW).matches;
}

/** Sidebar open/collapsed, saved across visits. */
export function useSidebar(): SidebarState {
  const [wanted, setWanted] = useState(saved);
  const [narrow, setNarrow] = useState(matchesNarrow);

  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const query = window.matchMedia(NARROW);
    const onChange = (e: MediaQueryListEvent) => setNarrow(e.matches);
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, []);

  const setCollapsed = useCallback((next: boolean) => {
    try {
      localStorage.setItem(KEY, next ? "collapsed" : "open");
    } catch {
      // storage blocked: the choice lasts for this visit only
    }
    setWanted(next);
  }, []);

  const collapsed = wanted && !narrow;
  // Stable identity, so context consumers skip App's health-poll re-renders.
  return useMemo(() => ({ collapsed, narrow, setCollapsed }), [collapsed, narrow, setCollapsed]);
}
