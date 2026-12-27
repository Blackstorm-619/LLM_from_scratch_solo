// Entries from the chapter 7 test split (data/instruction-data.json, last 110).
// `recorded` is this repo's 355M model's greedy response from the evaluation run
// (data/instruction-data-with-response-355M.json); `reference` is the dataset's answer.

export interface InstructPreset {
  id: string;
  label: string;
  instruction: string;
  input: string;
  reference: string;
  recorded: string;
}

export const INSTRUCT_PRESETS: readonly InstructPreset[] = [
  {
    id: "simile",
    label: "Simile",
    instruction: "Rewrite the sentence using a simile.",
    input: "The car is very fast.",
    reference: "The car is as fast as lightning.",
    recorded: "The car is as fast as a cheetah.",
  },
  {
    id: "clouds",
    label: "Thunderstorm clouds",
    instruction: "What type of cloud is typically associated with thunderstorms?",
    input: "",
    reference: "The type of cloud typically associated with thunderstorms is cumulonimbus.",
    recorded: "The type of cloud typically associated with thunderstorms is a cumulus.",
  },
  {
    id: "austen",
    label: "Pride and Prejudice",
    instruction: "Name the author of 'Pride and Prejudice'.",
    input: "",
    reference: "Jane Austen.",
    recorded: "The author of 'Pride and Prejudice' is Jane Austen.",
  },
  {
    id: "could",
    label: "Question with could",
    instruction: 'Transform the following sentence into a question using "could."',
    input: "You can help me tomorrow.",
    reference: "Could you help me tomorrow?",
    recorded: "Could you help me tomorrow?",
  },
];

export const PRESET_SOURCE = "Chapter 7 test set";
