"""The PETS front door: one small window that opens any of the three GUIs.

Open it with ``pets`` (after ``pip install -e .``) or with
``python -m eye_tracking_system_tools.annotation``.

Pick a block folder once, then press Preprocess, Annotate or Explore. Each tool
opens as its own program, with the block filled in where the tool takes one,
so a crash in one never closes the others. A tool this version of PETS does not
have yet is shown greyed out.

The front door imports none of the GUIs: it only starts them.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PyQt6 import QtCore, QtWidgets

_PKG = "eye_tracking_system_tools.annotation"
_BLOCK_RE = re.compile(r"^block_(\d+)$", re.IGNORECASE)
SETTINGS_ORG = "PETS"
SETTINGS_APP = "front_door"


@dataclass(frozen=True)
class BlockParts:
    """A block folder laid out as ``<experiment>/<animal>/<date>/block_NNN``."""

    experiment: Path
    animal: str
    date: str
    number: str


def block_parts(block: Path | str | None) -> BlockParts | None:
    """Read experiment, animal, date and block number from a block folder's path."""
    if not block:
        return None
    path = Path(block)
    m = _BLOCK_RE.match(path.name)
    if m is None or len(path.parents) < 3:
        return None
    return BlockParts(
        experiment=path.parents[2],
        animal=path.parents[1].name,
        date=path.parent.name,
        number=m.group(1),
    )


def _preprocess_args(block: Path | None) -> list[str]:
    parts = block_parts(block)
    if parts is None:
        return []  # the tool's own start dialog asks
    args = [
        "--experiment-path", str(parts.experiment),
        "--animal", parts.animal,
        "--block", parts.number,
    ]
    # The Preprocessing GUI picks blocks by number across all dates of an animal.
    # If this number exists on another date too, show its start dialog to choose.
    if _same_number_elsewhere(parts):
        args.append("--dialog")
    return args


def _same_number_elsewhere(parts: BlockParts) -> bool:
    animal_dir = parts.experiment / parts.animal
    try:
        dates = [d for d in animal_dir.iterdir() if d.is_dir() and d.name != parts.date]
    except OSError:
        return False
    for date_dir in dates:
        try:
            names = [c.name for c in date_dir.iterdir() if c.is_dir()]
        except OSError:
            continue
        for name in names:
            m = _BLOCK_RE.match(name)
            if m and int(m.group(1)) == int(parts.number):
                return True
    return False


def _annotate_args(block: Path | None) -> list[str]:
    # The annotator still asks where to save annotations, with the block filled in.
    return ["--block", str(block)] if block else []


def _explore_args(block: Path | None) -> list[str]:
    # Event Explorer works from annotation files across blocks; it asks for them.
    return []


@dataclass(frozen=True)
class Tool:
    key: str
    title: str
    what: str
    module: str
    args: Callable[[Path | None], list[str]]
    uses_block: bool

    def available(self) -> bool:
        try:
            return importlib.util.find_spec(self.module) is not None
        except ModuleNotFoundError:
            return False

    def command(self, block: Path | None) -> list[str]:
        return [sys.executable, "-m", self.module, *self.args(block)]


TOOLS: tuple[Tool, ...] = (
    Tool(
        "preprocess",
        "Preprocess",
        "Sync a block's videos and recordings, check the eyes, compute gaze and "
        "find saccades. Step by step, one tab per step.",
        f"{_PKG}.preprocessing_gui",
        _preprocess_args,
        True,
    ),
    Tool(
        "annotate",
        "Annotate",
        "Watch a synced block frame by frame and mark events on it, by hand or from suggestions.",
        f"{_PKG}.block_annotator",
        _annotate_args,
        True,
    ),
    Tool(
        "explore",
        "Explore",
        "Browse the events you marked, across blocks, with their traces.",
        f"{_PKG}.event_explorer",
        _explore_args,
        False,
    ),
)

OVERVIEW = """\
PETS has three tools. Each opens in its own window.

Preprocess: turns a recorded block into data you can analyse. Its tabs go in \
order: Sync, Verify, Kerr, Calibration, then Data Exploration, Saccades, \
Behavior and Sync-free. Press F1 inside it for its manual.

Annotate: plays a synced block frame by frame so you can mark events on it, \
by hand or by reviewing suggestions. \
It asks where to save your annotations.

Explore: reads the annotations you saved and lets you browse the events across \
blocks, with their eye traces and video.

The usual order: Preprocess a block, then Annotate it, then Explore.

Choose a block folder (…/<animal>/<date>/block_NNN) before pressing Preprocess \
or Annotate and it is filled in for you. Without one, each tool asks.

A greyed-out tool is not in this version of PETS yet."""

NOT_YET = "not on this version yet"


class FrontDoor(QtWidgets.QWidget):
    """The front door window."""

    def __init__(
        self,
        *,
        settings: QtCore.QSettings | None = None,
        launcher: Callable[[list[str]], object] | None = None,
        tools: tuple[Tool, ...] = TOOLS,
        block: Path | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("PETS")
        self._settings = settings or QtCore.QSettings(SETTINGS_ORG, SETTINGS_APP)
        self._launch = launcher or (lambda cmd: subprocess.Popen(cmd))
        self._tools = tools
        self._children: list[object] = []
        self._help: QtWidgets.QMessageBox | None = None

        layout = QtWidgets.QVBoxLayout(self)
        heading = QtWidgets.QLabel("<b>PETS</b>: what would you like to do?")
        layout.addWidget(heading)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Block folder:"))
        self.block_edit = QtWidgets.QLineEdit()
        self.block_edit.setPlaceholderText("…/<animal>/<date>/block_NNN (optional)")
        self.block_edit.textChanged.connect(self._on_block_changed)
        row.addWidget(self.block_edit, stretch=1)
        browse = QtWidgets.QPushButton("Choose…")
        browse.clicked.connect(self._choose_block)
        row.addWidget(browse)
        layout.addLayout(row)
        self.block_hint = QtWidgets.QLabel()
        self.block_hint.setWordWrap(True)
        layout.addWidget(self.block_hint)

        self.buttons: dict[str, QtWidgets.QPushButton] = {}
        grid = QtWidgets.QGridLayout()
        for i, tool in enumerate(tools):
            button = QtWidgets.QPushButton(tool.title)
            button.setMinimumHeight(40)
            button.setMinimumWidth(130)
            text = tool.what
            if not tool.available():
                button.setEnabled(False)
                text = f"{tool.what}  ({NOT_YET})"
            button.clicked.connect(lambda _=False, t=tool: self.open_tool(t.key))
            label = QtWidgets.QLabel(text)
            label.setWordWrap(True)
            grid.addWidget(button, i, 0)
            grid.addWidget(label, i, 1)
            self.buttons[tool.key] = button
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)

        bottom = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        bottom.addWidget(self.status, stretch=1)
        help_button = QtWidgets.QPushButton("Help")
        help_button.clicked.connect(self.show_help)
        bottom.addWidget(help_button)
        layout.addLayout(bottom)

        start = block if block is not None else self._settings.value("last_block", "", str)
        self.block_edit.setText(str(start) if start else "")
        self._on_block_changed(self.block_edit.text())
        self.resize(620, 300)

    # -- block ---------------------------------------------------------------
    def block(self) -> Path | None:
        text = self.block_edit.text().strip()
        return Path(text).expanduser() if text else None

    def _choose_block(self) -> None:
        start = str(self.block() or Path.home())
        chosen = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose a block folder", start)
        if chosen:
            self.block_edit.setText(chosen)

    def _on_block_changed(self, _text: str) -> None:
        block = self.block()
        if block is None:
            self.block_hint.setText("No block chosen: each tool will ask.")
        elif not block.is_dir():
            self.block_hint.setText("This folder does not exist.")
        elif block_parts(block) is None:
            self.block_hint.setText(
                "Not laid out as …/<animal>/<date>/block_NNN: Preprocess will ask for the block."
            )
        else:
            parts = block_parts(block)
            assert parts is not None
            self.block_hint.setText(f"{parts.animal}, {parts.date}, block {parts.number}")

    # -- tools ---------------------------------------------------------------
    def tool(self, key: str) -> Tool:
        return next(t for t in self._tools if t.key == key)

    def open_tool(self, key: str) -> list[str] | None:
        tool = self.tool(key)
        if not tool.available():
            self.status.setText(f"{tool.title} is {NOT_YET}.")
            return None
        block = self.block()
        if block is not None and not block.is_dir():
            self.status.setText("That block folder does not exist. Choose another, or clear it.")
            return None
        if block is not None:
            self._settings.setValue("last_block", str(block))
        cmd = tool.command(block if tool.uses_block else None)
        try:
            self._children.append(self._launch(cmd))
        except OSError as exc:
            self.status.setText(f"Could not open {tool.title}: {exc}")
            return None
        self.status.setText(f"Opening {tool.title}… its window can take a few seconds.")
        return cmd

    # -- help ----------------------------------------------------------------
    def show_help(self) -> QtWidgets.QMessageBox:
        if self._help is None:
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("PETS: the three tools")
            box.setText("PETS has three tools.")
            box.setInformativeText(OVERVIEW.split("\n\n", 1)[1])
            box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Close)
            box.setModal(False)
            self._help = box
        self._help.show()
        self._help.raise_()
        return self._help


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="pets",
        description="PETS front door: open Preprocess, Annotate or Explore.",
    )
    parser.add_argument("--block", type=Path, default=None, help="Block folder to start with")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = FrontDoor(block=args.block)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
