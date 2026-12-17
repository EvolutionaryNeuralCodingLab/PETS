"""Start a graduation: a branch from main with only finished paths from a working branch.

    python scripts/graduate.py <name> --from <working-branch> <path> [<path> ...]

Makes ``graduate/<name>`` from the latest ``origin/main``, copies the given paths
from the working branch, stages them, and runs the main guard. It commits
nothing and pushes nothing: review, run the tests, then commit and open a pull
request into main. Paths under ``development/`` are refused. See docs/branches.md.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def git(*args: str, check: bool = True) -> str:
    result = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    if check and result.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="what graduates, e.g. preprocessing-core")
    parser.add_argument("--from", dest="source", required=True, help="the working branch")
    parser.add_argument("paths", nargs="+", help="files or folders to bring to main")
    args = parser.parse_args(argv)

    bad = [p for p in args.paths if p.replace("\\", "/").strip("./").startswith("development")]
    if bad:
        sys.exit(f"Refused: {', '.join(bad)} is under development/, which never goes to main.")
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("Commit or stash your changes first: the working tree must be clean.")

    branch = f"graduate/{args.name}"
    git("fetch", "origin")
    git("rev-parse", "--verify", args.source)
    if git("rev-parse", "--verify", "--quiet", branch, check=False):
        sys.exit(f"{branch} already exists.")
    git("switch", "-c", branch, "origin/main")
    git("checkout", args.source, "--", *args.paths)
    print(f"On {branch}, from origin/main, with these paths from {args.source}:")
    print(git("diff", "--cached", "--stat", "origin/main"), flush=True)

    guard = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "check_main_has_no_development.py")], cwd=REPO
    )
    print(
        "\nNext: fix anything above that points into development/, run "
        "`python -m pytest tests`, then commit, "
        f"`git push -u origin {branch}`, and open a pull request into main."
    )
    return guard.returncode


if __name__ == "__main__":
    sys.exit(main())
