export const REPO_URL = "https://github.com/Blackstorm-619/LLM_from_scratch_solo";
export const BOOK_URL = "https://www.manning.com/books/build-a-large-language-model-from-scratch";

/** Who built this and what it follows. Shown in the sidebar, or the footer on small screens. */
export function Credits() {
  return (
    <p className="credits">
      Built by{" "}
      <a href={REPO_URL} target="_blank" rel="noreferrer">
        Blackstorm-619
      </a>{" "}
      from Sebastian Raschka's{" "}
      <a href={BOOK_URL} target="_blank" rel="noreferrer">
        <cite>Build a Large Language Model (From Scratch)</cite>
      </a>
    </p>
  );
}
