import type { ModelRole } from "../api/types";
import type { TabId } from "../hooks/useHashTab";

export interface TabDef {
  id: TabId;
  label: string;
  role: ModelRole;
  lede: string;
}

export const TABS: readonly TabDef[] = [
  {
    id: "playground",
    label: "Playground",
    role: "base",
    lede: "Pretrained GPT-2 124M continues your text. Tap or hover any token to look inside.",
  },
  {
    id: "instruct",
    label: "Instruct",
    role: "instruct",
    lede: "GPT-2 355M, fine-tuned on 1,100 instructions in chapter 7.",
  },
  {
    id: "spam",
    label: "Spam Detector",
    role: "classifier",
    lede: "GPT-2 124M with a two-class head, fine-tuned in chapter 6 to flag SMS spam.",
  },
];

/** Every model role the API serves (one per tab). */
export const ROLE_COUNT = new Set(TABS.map((t) => t.role)).size;

export function tabFor(id: TabId): TabDef {
  return TABS.find((t) => t.id === id) ?? (TABS[0] as TabDef);
}
