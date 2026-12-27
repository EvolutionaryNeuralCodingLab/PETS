"""The GUIs sit on one shared base and never lean on each other.

- ``annotation/shared/`` (the base) imports no GUI.
- A GUI imports the base, never another GUI.
- Code that is not a GUI (analysis, preprocessing, ...) imports no GUI.

Imports are read from the source (inside functions too), so nothing is run.
"""

from __future__ import annotations

import ast
from pathlib import Path

PKG = "eye_tracking_system_tools"
ROOT = Path(__file__).resolve().parents[1] / "src" / PKG

GUIS = {
    "preprocessing_gui": f"{PKG}.annotation.preprocessing_gui",
    "block_annotator": f"{PKG}.annotation.block_annotator",
    "event_explorer": f"{PKG}.annotation.event_explorer",
    "saccade_viewer": f"{PKG}.analysis.saccade_viewer",
}
SHARED = f"{PKG}.annotation.shared"


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    here = _module_name(path)
    package = here if path.name == "__init__.py" else here.rsplit(".", 1)[0]
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            found.append((node.lineno, mod))
    return found


def _owner(module: str) -> str | None:
    for name, prefix in GUIS.items():
        if module == prefix or module.startswith(prefix + "."):
            return name
    if module == SHARED or module.startswith(SHARED + "."):
        return "shared"
    return None


def _all_files() -> list[Path]:
    return sorted(p for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts)


def test_layers_hold() -> None:
    broken: list[str] = []
    for path in _all_files():
        me = _owner(_module_name(path))
        for line, mod in _imports(path):
            target = _owner(mod)
            if target is None or target == "shared" or target == me:
                continue
            # target is a GUI that is not this file's own GUI.
            who = me or "non-GUI code"
            broken.append(f"{path.relative_to(ROOT)}:{line} ({who}) imports {mod}")
    assert not broken, "GUI layering broken:\n" + "\n".join(broken)


def test_the_check_sees_imports() -> None:
    """A guard against the check silently reading nothing after a rename."""
    panel = ROOT / "annotation" / "shared" / "explore_video_panel.py"
    assert any(mod == f"{SHARED}.video_widget" for _, mod in _imports(panel))


def test_shared_base_exists() -> None:
    assert (ROOT / "annotation" / "shared" / "__init__.py").is_file()
