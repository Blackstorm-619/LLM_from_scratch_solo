import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { healthUp, jsonResponse, mockFetch, modelInfo, renderWithHealth } from "../test/helpers";
import { SpamDetector } from "./SpamDetector";

const SPAM = { label: "spam", confidence: 0.6218, probabilities: { "not spam": 0.3782, spam: 0.6218 } };

/** A fetch answer the test releases by hand, to observe the loading state. */
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

describe("SpamDetector", () => {
  it("shows idle, loading, then the verdict with the book check", async () => {
    const answer = deferred<Response>();
    const fetchMock = mockFetch(() => answer.promise);
    renderWithHealth(<SpamDetector />);

    expect(screen.getByText(/The verdict appears here/)).toBeTruthy();
    expect(screen.getByText("95.67%")).toBeTruthy(); // from model metadata

    fireEvent.click(screen.getByRole("button", { name: "Classify" }));
    expect(await screen.findAllByText("Classifying…")).not.toHaveLength(0);
    expect(fetchMock).toHaveBeenCalledWith("/api/classify", expect.anything());

    answer.resolve(jsonResponse(SPAM));
    expect(await screen.findByText("62.2% confident")).toBeTruthy();
    expect(screen.getByText("Same label as the book: spam.")).toBeTruthy();
    expect(screen.getByRole("figure").textContent).toContain("Spam probability 62.2%, not spam probability 37.8%");
  });

  it("shows the error with a retry that sends the same message again", async () => {
    let calls = 0;
    const sent: unknown[] = [];
    mockFetch((_path, body) => {
      sent.push(body);
      calls += 1;
      return calls === 1
        ? jsonResponse({ error: { code: "model_busy", message: "busy", details: null } }, 503)
        : jsonResponse(SPAM);
    });
    renderWithHealth(<SpamDetector />);

    fireEvent.click(screen.getByRole("button", { name: "Classify" }));
    expect(await screen.findByText("The model is busy with another request.")).toBeTruthy();

    fireEvent.change(screen.getByRole("textbox", { name: "Message" }), { target: { value: "edited after the failure" } });
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("62.2% confident")).toBeTruthy();
    expect(sent[1]).toEqual(sent[0]);
  });

  it("marks a verdict as out of date once the message changes", async () => {
    mockFetch(() => jsonResponse(SPAM));
    renderWithHealth(<SpamDetector />);
    fireEvent.click(screen.getByRole("button", { name: "Classify" }));
    await screen.findByText("62.2% confident");

    fireEvent.change(screen.getByRole("textbox", { name: "Message" }), { target: { value: "something else" } });
    expect(screen.getByText(/The message has changed since this verdict/)).toBeTruthy();
  });

  it("can't classify while the API is down or the model is missing", () => {
    const view = renderWithHealth(<SpamDetector />, healthUp({ phase: "down", health: null }));
    expect(screen.getByRole("button", { name: "Classify" }).hasAttribute("disabled")).toBe(true);
    view.unmount();

    renderWithHealth(<SpamDetector />, healthUp({ models: [modelInfo("classifier", false)] }));
    expect(screen.getByRole("button", { name: "Classify" }).hasAttribute("disabled")).toBe(true);
  });
});
