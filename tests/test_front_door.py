"""The PETS front door opens the right tool, with the right block, and never traps."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtCore = pytest.importorskip("PyQt6.QtCore")
QtWidgets = pytest.importorskip("PyQt6.QtWidgets")

from eye_tracking_system_tools.annotation import launcher  # noqa: E402
from eye_tracking_system_tools.annotation.launcher import (  # noqa: E402
    NOT_YET,
    TOOLS,
    FrontDoor,
    Tool,
    block_parts,
)


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(autouse=True)
def every_tool_present(monkeypatch):
    """Act as if all three tools are installed, whatever this version holds.

    On main, Annotate and Explore may not be there yet; the tests below are
    about what the front door does, not about which tools this version has.
    """
    real = launcher.Tool.available
    monkeypatch.setattr(
        launcher.Tool,
        "available",
        lambda self: True if self.module.startswith("eye_tracking_system_tools.annotation.") else real(self),
    )


@pytest.fixture
def settings(tmp_path):
    return QtCore.QSettings(str(tmp_path / "front_door.ini"), QtCore.QSettings.Format.IniFormat)


@pytest.fixture
def block(tmp_path) -> Path:
    path = tmp_path / "exp" / "PV_1" / "2026_01_01" / "block_011"
    path.mkdir(parents=True)
    return path


class Recorder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str]) -> object:
        self.calls.append(cmd)
        return object()


def _door(qapp, settings, **kw) -> tuple[FrontDoor, Recorder]:
    rec = Recorder()
    door = FrontDoor(settings=settings, launcher=rec, **kw)
    return door, rec


def test_block_parts(block):
    parts = block_parts(block)
    assert parts is not None
    assert (parts.animal, parts.date, parts.number) == ("PV_1", "2026_01_01", "011")
    assert parts.experiment == block.parents[2]
    assert block_parts(block.parent) is None
    assert block_parts(None) is None
    assert block_parts("") is None


def test_preprocess_gets_the_block(block):
    args = launcher._preprocess_args(block)
    assert args == [
        "--experiment-path", str(block.parents[2]),
        "--animal", "PV_1",
        "--block", "011",
    ]


def test_preprocess_asks_when_the_number_is_on_two_dates(block):
    (block.parents[1] / "2026_02_02" / "block_11").mkdir(parents=True)
    assert launcher._preprocess_args(block)[-1] == "--dialog"


def test_preprocess_without_a_laid_out_block_asks(tmp_path):
    assert launcher._preprocess_args(tmp_path) == []
    assert launcher._preprocess_args(None) == []


def test_annotate_and_explore_args(block):
    assert launcher._annotate_args(block) == ["--block", str(block)]
    assert launcher._annotate_args(None) == []
    assert launcher._explore_args(block) == []


def test_preprocess_is_always_present():
    import importlib.util

    assert importlib.util.find_spec(TOOLS[0].module) is not None


def test_every_tool_names_a_real_module():
    assert [t.key for t in TOOLS] == ["preprocess", "annotate", "explore"]
    for tool in TOOLS:
        assert tool.module.startswith("eye_tracking_system_tools.annotation.")


def test_open_preprocess_runs_its_own_program(qapp, settings, block):
    door, rec = _door(qapp, settings, block=block)
    cmd = door.open_tool("preprocess")
    assert rec.calls == [cmd]
    assert cmd[:3] == [sys.executable, "-m", "eye_tracking_system_tools.annotation.preprocessing_gui"]
    assert "--animal" in cmd and "PV_1" in cmd
    assert "Opening Preprocess" in door.status.text()


def test_explore_gets_no_block(qapp, settings, block):
    door, rec = _door(qapp, settings, block=block)
    cmd = door.open_tool("explore")
    assert cmd == [sys.executable, "-m", "eye_tracking_system_tools.annotation.event_explorer"]


def test_last_block_is_remembered(qapp, settings, block):
    door, _ = _door(qapp, settings, block=block)
    door.open_tool("annotate")
    again, _ = _door(qapp, settings)
    assert again.block() == block
    assert "PV_1, 2026_01_01, block 011" in again.block_hint.text()


def test_missing_block_folder_opens_nothing(qapp, settings, tmp_path):
    door, rec = _door(qapp, settings, block=tmp_path / "gone")
    assert door.open_tool("preprocess") is None
    assert rec.calls == []
    assert "does not exist" in door.status.text()


def test_no_block_lets_each_tool_ask(qapp, settings):
    door, rec = _door(qapp, settings)
    assert door.block() is None
    door.open_tool("annotate")
    assert rec.calls[0][3:] == []


def test_a_missing_tool_is_greyed_out(qapp, settings):
    tools = TOOLS + (
        Tool("ghost", "Ghost", "Not here.", "eye_tracking_system_tools.no_such_gui", lambda b: [], False),
    )
    door, rec = _door(qapp, settings, tools=tools)
    assert not door.buttons["ghost"].isEnabled()
    assert door.open_tool("ghost") is None
    assert NOT_YET in door.status.text()
    assert rec.calls == []


def test_help_is_not_modal_and_closes(qapp, settings):
    door, _ = _door(qapp, settings)
    door.show()
    box = door.show_help()
    qapp.processEvents()
    assert box.isVisible()
    assert not box.isModal()
    assert QtWidgets.QApplication.activeModalWidget() is None
    for tool in ("Preprocess", "Annotate", "Explore"):
        assert tool in box.informativeText()
    box.button(QtWidgets.QMessageBox.StandardButton.Close).click()
    qapp.processEvents()
    assert not box.isVisible()
    assert door.show_help() is box
    box.close()
    door.close()


def test_module_entry_point_answers_help():
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    out = subprocess.run(
        [sys.executable, "-m", "eye_tracking_system_tools.annotation", "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert "front door" in out.stdout
