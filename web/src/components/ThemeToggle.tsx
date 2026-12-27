import { useThemeContext } from "../hooks/useTheme";

function SunIcon() {
  return (
    <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
      <circle cx="8" cy="8" r="3" fill="currentColor" />
      <g stroke="currentColor" strokeWidth="1.4" strokeLinecap="round">
        <path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1" />
      </g>
    </svg>
  );
}

function MoonIcon() {
  return (
    <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
      <path d="M13.5 9.6A5.6 5.6 0 0 1 6.4 2.5a5.6 5.6 0 1 0 7.1 7.1Z" fill="currentColor" />
    </svg>
  );
}

/**
 * Light/dark switch: one button, so a click anywhere on the pill flips the theme.
 * Exposed as a switch ("Dark theme", on or off) for assistive tech.
 */
export function ThemeToggle() {
  const [theme, setTheme] = useThemeContext();
  const dark = theme === "dark";
  return (
    <button
      type="button"
      className="theme-toggle"
      role="switch"
      aria-checked={dark}
      aria-label="Dark theme"
      onClick={() => setTheme(dark ? "light" : "dark")}
    >
      <span className="theme-toggle-option" data-active={!dark}>
        <SunIcon />
      </span>
      <span className="theme-toggle-option" data-active={dark}>
        <MoonIcon />
      </span>
    </button>
  );
}
