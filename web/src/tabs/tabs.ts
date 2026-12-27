import type { ModelRole } from "../api/types";
import type { TabId } from "../hooks/useHashTab";

export interface TabDef {
  id: TabId;
  label: string;
  /** One line under the label in the sidebar: what the tab does. */
  hint: string;
  role: ModelRole;
  lede: string;
}

export const TABS: readonly TabDef[] = [
  {
    id: "playground",
    label: "Playground",
    hint: "Continue any text",
    role: "base",
    lede: "Pretrained GPT-2 124M continues your text one token at a time. Hover a token to see what else it considered.",
  },
  {
    id: "instruct",
    label: "Instruct",
    hint: "Follow an instruction",
    role: "instruct",
    lede: "GPT-2 355M fine-tuned on 1,100 instructions (chapter 7). Give it a task and, optionally, some input to work on.",
  },
  {
    id: "spam",
    label: "Spam Detector",
    hint: "Spam or not spam",
    role: "classifier",
    lede: "GPT-2 124M with a two-class head, fine-tuned on SMS messages (chapter 6). Paste a message to classify it.",
  },
];

/** Every model role the API serves (one per tab). */
export const ROLE_COUNT = new Set(TABS.map((t) => t.role)).size;

export function tabFor(id: TabId): TabDef {
  return TABS.find((t) => t.id === id) ?? (TABS[0] as TabDef);
}
