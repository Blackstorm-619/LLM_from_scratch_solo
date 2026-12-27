import { useSidebarContext } from "../hooks/useSidebar";
import type { TabDef } from "../tabs/tabs";
import { SidebarToggle } from "./SidebarToggle";
import { ThemeToggle } from "./ThemeToggle";

interface Props {
  tab: TabDef;
}

/** Title and lede of a tab: show-sidebar button on the left while collapsed, theme toggle on the right. */
export function TabHeader({ tab }: Props) {
  const { collapsed } = useSidebarContext();
  return (
    <header className="tab-header">
      {collapsed && <SidebarToggle action="show" />}
      <div className="tab-header-text">
        <h1>{tab.label}</h1>
        <p className="lede">{tab.lede}</p>
      </div>
      <ThemeToggle />
    </header>
  );
}
