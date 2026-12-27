import { useEffect, useRef } from "react";

import { useSidebarContext } from "../hooks/useSidebar";

export const SIDEBAR_ID = "sidebar";

type Action = "hide" | "show";

/** The button that should take focus once the toggle it hands over to is on screen. */
let focusNext: Action | null = null;

function PanelIcon() {
  return (
    <svg viewBox="0 0 16 16" width="16" height="16" fill="none" aria-hidden="true">
      <rect x="1.75" y="2.75" width="12.5" height="10.5" rx="2" stroke="currentColor" strokeWidth="1.4" />
      <path d="M6 3v10" stroke="currentColor" strokeWidth="1.4" />
    </svg>
  );
}

/**
 * Hide or show the sidebar. One sits in the sidebar (hide) and one in the tab
 * header while it is collapsed (show); focus moves to whichever is left visible.
 */
export function SidebarToggle({ action }: { action: Action }) {
  const { collapsed, setCollapsed } = useSidebarContext();
  const button = useRef<HTMLButtonElement>(null);
  const hide = action === "hide";
  const label = hide ? "Hide sidebar" : "Show sidebar";

  // Runs after the commit that mounted this button or lifted the sidebar's inert,
  // so the target is focusable by then.
  useEffect(() => {
    if (focusNext === action && button.current) {
      focusNext = null;
      button.current.focus();
    }
  }, [action, collapsed]);

  return (
    <button
      ref={button}
      type="button"
      className="icon-button sidebar-toggle"
      aria-label={label}
      title={label}
      aria-controls={SIDEBAR_ID}
      aria-expanded={hide}
      onClick={() => {
        focusNext = hide ? "show" : "hide";
        setCollapsed(hide);
      }}
    >
      <PanelIcon />
    </button>
  );
}
