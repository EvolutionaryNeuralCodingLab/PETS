"""Check that this tree has no ``development/`` folder and no path into one.

main holds only finished, tested work. Work in progress lives in
``development/<piece of work>/`` on working branches, and nothing on main may
point there. This check runs on every pull request into main (GitHub), and as
a test (``tests/test_main_has_no_development.py``).

    python scripts/check_main_has_no_development.py      # exit 1 on a problem

It looks at the files git tracks. A mention is a path into the folder
(``development/``, ``development\\``, or ``"development"`` used as a path
part), not the word: "development mode" is fine.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Files that explain the rule may name the folder.
EXPLAINS_THE_RULE = {
    ".github/workflows/main-guard.yml",
    "CONTRIBUTING.md",
    "docs/branches.md",
    "scripts/check_main_has_no_development.py",
    "scripts/graduate.py",
    "tests/test_main_has_no_development.py",
}

MENTION = re.compile(r"""(?<![\w.-])development[/\\]|["']development["']""")


def tracked_files(repo: Path = REPO) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def problems(paths: list[str], read_text) -> list[str]:
    """Return one line per problem. ``read_text(path)`` gives a file's text, or None."""
    found = []
    for path in paths:
        norm = path.replace("\\", "/")
        if norm == "development" or norm.startswith("development/"):
            found.append(f"{path}: is inside development/")
            continue
        if norm in EXPLAINS_THE_RULE:
            continue
        text = read_text(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if MENTION.search(line):
                found.append(f"{path}:{lineno}: points into development/: {line.strip()[:120]}")
    return found


def _read(repo: Path):
    def read_text(path: str):
        try:
            data = (repo / path).read_bytes()
        except OSError:
            return None
        if b"\0" in data[:8192]:
            return None  # binary
        return data.decode("utf-8", errors="replace")

    return read_text


def main() -> int:
    found = problems(tracked_files(REPO), _read(REPO))
    if not found:
        print("OK: no development/ folder and no path into one.")
        return 0
    print(f"{len(found)} problem(s). main may not hold or point into development/:")
    for line in found:
        print("  " + line)
    print(
        "Finished work goes into src/ (with its tests); work in progress stays on a "
        "working branch. See docs/branches.md."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
