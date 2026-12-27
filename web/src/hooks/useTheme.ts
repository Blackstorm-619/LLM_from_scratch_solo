import { createContext, useCallback, useContext, useEffect, useState } from "react";

export type Theme = "light" | "dark";

/**
 * The theme and its setter, provided by App so any header can show the toggle.
 * The no-op default is deliberate: tab tests render a tab (and so its toggle)
 * without App, where the toggle just shows light.
 */
export const ThemeContext = createContext<[Theme, (theme: Theme) => void]>(["light", () => {}]);

export function useThemeContext(): [Theme, (theme: Theme) => void] {
  return useContext(ThemeContext);
}

function current(): Theme {
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

/** The page theme. index.html sets it before first paint; this keeps it in sync and saved. */
export function useTheme(): [Theme, (theme: Theme) => void] {
  const [theme, setThemeState] = useState<Theme>(current);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  // Follow the OS setting until the visitor picks a theme themselves.
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return; // e.g. jsdom
    const query = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = (e: MediaQueryListEvent) => {
      let saved: string | null = null;
      try {
        saved = localStorage.getItem("theme");
      } catch {
        // storage blocked: just follow the OS
      }
      if (saved === null) setThemeState(e.matches ? "dark" : "light");
    };
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, []);

  const setTheme = useCallback((next: Theme) => {
    try {
      localStorage.setItem("theme", next);
    } catch {
      // storage blocked: the choice lasts for this visit only
    }
    setThemeState(next);
  }, []);

  return [theme, setTheme];
}
