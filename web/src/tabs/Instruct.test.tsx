import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { generationEvents, healthUp, mockFetch, modelInfo, renderWithHealth, sseResponse } from "../test/helpers";
import { Instruct } from "./Instruct";

const SFT = ["The", " car", " is", " as", " fast", " as", " a", " che", "etah", "."];
const BASE = ["The", " car", " is", " very", " fast", "."];

const generate = () => fireEvent.click(screen.getByRole("button", { name: "Generate response" }));

describe("Instruct", () => {
  it("streams the response and checks it against the recorded evaluation run", async () => {
    const fetchMock = mockFetch(() => sseResponse(generationEvents(SFT, "eos")));
    renderWithHealth(<Instruct />);
    expect(screen.getByText(/The response appears here/)).toBeTruthy();

    generate();
    expect(await screen.findByText("Same response this model gave in the chapter 7 evaluation run.")).toBeTruthy();
    expect(screen.getByText("The car is as fast as lightning.")).toBeTruthy(); // test-set answer
    expect(screen.getByText("reached end of text")).toBeTruthy(); // metrics pill

    const [path, init] = fetchMock.mock.calls[0] ?? [];
    expect(path).toBe("/api/instruct/stream");
    expect(JSON.parse(String(init?.body))).toMatchObject({
      instruction: "Rewrite the sentence using a simile.",
      input: "The car is very fast.",
      temperature: 0,
    });
  });

  it("runs base GPT-2 on the same prompt only after the instruction-tuned response", async () => {
    const fetchMock = mockFetch((path) =>
      sseResponse(path === "/api/instruct/stream" ? generationEvents(SFT, "eos") : generationEvents(BASE, "length", "base")),
    );
    renderWithHealth(<Instruct />);
    fireEvent.click(screen.getByRole("switch", { name: "Compare with base GPT-2" }));
    generate();

    expect(await screen.findByText(/The base model ran to the 128-token limit/)).toBeTruthy();
    expect(fetchMock.mock.calls.map((c) => c[0])).toEqual(["/api/instruct/stream", "/api/generate/stream"]);
    const baseBody = JSON.parse(String(fetchMock.mock.calls[1]?.[1]?.body)) as { prompt: string; temperature: number };
    expect(baseBody.temperature).toBe(0);
    expect(baseBody.prompt).toMatch(/^Below is an instruction[\s\S]*### Input:\nThe car is very fast\.\n\n### Response:\n$/);
  });

  it("shows the raw prompt with the masking boundary and real token counts", async () => {
    mockFetch(() => sseResponse(generationEvents(SFT, "eos")));
    renderWithHealth(<Instruct />);
    fireEvent.click(screen.getByRole("switch", { name: "Show raw prompt" }));

    const raw = () => screen.getByLabelText(/The prompt sent to the model/).textContent ?? "";
    expect(raw()).toContain("### Instruction:\nRewrite the sentence using a simile.");
    expect(raw()).toContain("(the response)");
    expect(screen.getByRole("img", { name: "Masking starts here" })).toBeTruthy();

    generate();
    await screen.findByText(/Same response this model gave/);
    expect(raw()).toContain("The car is as fast as a cheetah.<|endoftext|>");
    const strip = screen.getByRole("list", { name: "Tokens in one training example" }).textContent;
    expect(strip).toContain("Prompt51");
    expect(strip).toContain("Response10");
  });

  it("shows a failure from inside the stream, with a retry", async () => {
    mockFetch(() => sseResponse([{ event: "error", data: { code: "generation_failed", message: "Generation failed" } }]));
    renderWithHealth(<Instruct />);
    generate();
    expect(await screen.findByText("Generation failed on the server.")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
  });

  it("explains why compare is off when the base model is missing", () => {
    renderWithHealth(<Instruct />, healthUp({ models: [modelInfo("instruct"), modelInfo("base", false)] }));
    const toggle = screen.getByRole("switch", { name: "Compare with base GPT-2" });
    expect(toggle.hasAttribute("disabled")).toBe(true);
    expect(toggle.getAttribute("title")).toBe("The base model isn't loaded on the server.");
  });
});
