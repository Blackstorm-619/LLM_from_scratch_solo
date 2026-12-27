import { useCallback, useEffect, useState } from "react";

export const TAB_IDS = ["playground", "instruct", "spam"] as const;
export type TabId = (typeof TAB_IDS)[number];

function parseHash(): TabId | null {
  const id = window.location.hash.replace(/^#\/?/, "");
  return (TAB_IDS as readonly string[]).includes(id) ? (id as TabId) : null;
}

/** The active tab, kept in the URL hash (#/instruct) so reloads and links keep it. */
export function useHashTab(): [TabId, (tab: TabId) => void] {
  const [tab, setTabState] = useState<TabId>(() => parseHash() ?? "playground");

  useEffect(() => {
    // Hashes that aren't tab ids (in-page anchors) leave the current tab alone.
    const onHash = () => {
      const next = parseHash();
      if (next) setTabState(next);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const setTab = useCallback((next: TabId) => {
    window.location.hash = `/${next}`;
  }, []);

  return [tab, setTab];
}
