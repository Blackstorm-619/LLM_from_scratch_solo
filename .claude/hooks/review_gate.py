"""Stop hook: ask for an independent code review once per batch of changes.

Claude Code runs this when the main agent is about to end its turn. If source
files (.py/.ts/.tsx) changed since the last review, it blocks the stop with a
reason telling the agent to delegate a review to the ``code-reviewer``
subagent. Otherwise it exits silently.

"Changed" means: uncommitted changes (including untracked files) plus files
touched by commits made since the last review. A fingerprint of their contents
is stored in ``.claude/.review-state.json`` so the same diff is never reviewed
twice.

At most one review is requested per user prompt. After the gate blocks once, it
stays quiet ("pending") for the rest of that prompt, including later turns
started by background-task notifications, and records follow-up edits (such as
fixes made in response to the review) as reviewed. Run with ``--reset`` from a
UserPromptSubmit hook to re-arm it when the user sends a new message; injected
notifications and subagent hand-backs, which also fire that hook, are ignored.

Standard library only; failures never block the agent (fail open).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REVIEW_EXTENSIONS = (".py", ".ts", ".tsx")
SKIP_PARTS = {"node_modules", ".venv", "dist", "build", "__pycache__"}
MAX_FILES_LISTED = 40
# UserPromptSubmit also fires for messages the harness injects (background-task
# notifications, subagent hand-backs). Those must not re-arm the gate.
NON_USER_PROMPT_MARKERS = (
    "<task-notification>",
    "[SYSTEM NOTIFICATION",
    "<agent-message",
    "[Subagent hand-back]",
    "Another Claude session sent a message",
)


def is_user_prompt(prompt: object) -> bool:
    if not isinstance(prompt, str):
        return True  # unknown payload shape: behave as before (re-arm)
    head = prompt.lstrip()[:2000]
    return not any(marker in head for marker in NON_USER_PROMPT_MARKERS)


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, encoding="utf-8", check=True
    )
    return result.stdout


def is_reviewable(path: str) -> bool:
    return path.endswith(REVIEW_EXTENSIONS) and not SKIP_PARTS.intersection(Path(path).parts)


def changed_files(root: Path, since_head: str | None) -> list[str]:
    """Return reviewable files (relative to the repo root ``root``) changed since review.

    Uses NUL-separated git output so paths with spaces or non-ASCII characters
    are not C-quoted.
    """
    files: set[str] = set()
    entries = git(root, "status", "--porcelain", "-z", "--untracked-files=all").split("\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        files.add(entry[3:])
        if entry[0] in "RC":
            i += 1  # a rename/copy is followed by its original path; skip it
    head = git(root, "rev-parse", "HEAD").strip()
    if since_head and since_head != head:
        # The stored commit may no longer exist (rebase etc.).
        with contextlib.suppress(subprocess.CalledProcessError):
            diff = git(root, "diff", "--name-only", "-z", since_head, head)
            files.update(f for f in diff.split("\0") if f)
    # Deleted files have nothing left to review.
    return sorted(f for f in files if is_reviewable(f) and (root / f).is_file())


def fingerprint(root: Path, files: list[str]) -> str:
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode())
        digest.update(hashlib.sha256((root / name).read_bytes()).digest())
    return digest.hexdigest()


def main(argv: list[str]) -> int:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        payload = {}

    project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or ".")
    state_path = project / ".claude" / ".review-state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        state = {}

    if "--reset" in argv:  # new user prompt: allow one review again
        if state.get("pending") and is_user_prompt(payload.get("prompt")):
            state["pending"] = False
            state_path.write_text(json.dumps(state), encoding="utf-8")
        return 0

    try:
        # git prints paths relative to the repo root, which may sit above the project.
        root = Path(git(project, "rev-parse", "--show-toplevel").strip())
        files = changed_files(root, state.get("head"))
        head = git(root, "rev-parse", "HEAD").strip()
    except (OSError, subprocess.CalledProcessError):
        return 0  # not a git repo / git missing: never block

    pending = bool(state.get("pending"))
    new_state: dict[str, object] = {
        "head": head,
        "fingerprint": fingerprint(root, files) if files else None,
        "pending": pending,
    }
    already_reviewed = not files or new_state["fingerprint"] == state.get("fingerprint")
    if payload.get("stop_hook_active") and not pending:
        return 0  # continuation caused by something else: don't mark anything reviewed
    if already_reviewed or pending:
        # Nothing new, or a review was already requested for this prompt: record the
        # current state (including review follow-up fixes) as reviewed.
        if new_state != state:
            state_path.write_text(json.dumps(new_state), encoding="utf-8")
        return 0

    new_state["pending"] = True
    state_path.write_text(json.dumps(new_state), encoding="utf-8")
    listed = files[:MAX_FILES_LISTED]
    extra = len(files) - len(listed)
    file_list = "\n".join(f"- {f}" for f in listed)
    if extra:
        file_list += f"\n- ...and {extra} more (see git status)"
    reason = (
        "Independent review gate: these source files changed since the last review:\n"
        f"{file_list}\n\n"
        "Before finishing, launch the `code-reviewer` subagent (Agent tool, "
        "subagent_type='code-reviewer') with exactly this file list. Do not pass it "
        "your own conclusions. Then fix confirmed important issues (re-running "
        "ruff/mypy/pytest), and briefly tell the user what the review found and "
        "what you changed or deliberately left."
    )
    print(json.dumps({"decision": "block", "reason": reason}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as exc:  # fail open: a broken hook must not trap the agent
        print(f"review_gate: {exc}", file=sys.stderr)
        sys.exit(0)
