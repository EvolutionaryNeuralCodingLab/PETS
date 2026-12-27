"""main never holds development/ and never points into it (see docs/branches.md).

The rule itself is checked only on main (or with ``PETS_CHECK_MAIN=1``):
working branches do carry ``development/``. The checker is tested everywhere.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_main_has_no_development", REPO / "scripts" / "check_main_has_no_development.py"
)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


def _on_main() -> bool:
    if os.environ.get("PETS_CHECK_MAIN") == "1" or os.environ.get("GITHUB_BASE_REF") == "main":
        return True
    try:
        branch = subprocess.run(
            ["git", "branch", "--show-current"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return False
    return branch == "main"


def test_checker_finds_folder_and_paths() -> None:
    files = {
        "development/x/notes.md": "",
        "src/a.py": 'OUT = REPO / "development" / "x"\n',
        "src/b.py": "# see development/x/notes.md\n",
        "src/c.py": "pip install -e .  # development mode\n",
        "docs/branches.md": "development/<piece>/ lives on working branches\n",
        "README.md": "C:\\PETS\\development\\x\n",
    }
    found = guard.problems(list(files), files.get)
    joined = "\n".join(found)
    assert "development/x/notes.md: is inside" in joined
    assert "src/a.py:1" in joined and "src/b.py:1" in joined and "README.md:1" in joined
    assert "src/c.py" not in joined
    assert "docs/branches.md" not in joined


def test_this_tree_follows_the_rule() -> None:
    if not _on_main():
        pytest.skip("Working branches carry development/; the rule holds on main.")
    found = guard.problems(guard.tracked_files(REPO), guard._read(REPO))
    assert not found, "\n".join(found)
