"""Shared pytest fixtures for the Preprocessing GUI tests.

The ``sample_block`` fixture provides a ready-to-use :class:`BlockSync`
instance pointing at the reference sample block on the developer's machine
(by default ``D:\\sample_data_for_eye_repo\\PV_106\\2025_09_04\\block_015``).
Set ``PETS_SAMPLE_BLOCK`` to any block folder laid out as
``<animal>/<date>/block_<num>`` to use another block, and
``PETS_BEHAVIOR_SAMPLE_BLOCK`` likewise for the behavior block. The animal,
date and block number are read from the path. Some tests write into the
block (e.g. ``analysis/self_kerr_refs.csv``), so point these at a disposable
copy, never at the original data. Tests that need it should request it; on
machines without the sample data they will be skipped automatically so CI
does not break.

The ``qapp_session`` fixture provides the one :class:`QApplication` of the
test run, so we can instantiate Qt widgets headlessly without ``pytest-qt``.
Every test that needs an application asks for it, and none makes its own: see
the fixture for why. If ``pytest-qt`` is installed its own ``qtbot``/``qapp``
will still work.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import pytest


SAMPLE_BLOCK_PATH = Path(
    os.environ.get(
        "PETS_SAMPLE_BLOCK",
        r"D:\sample_data_for_eye_repo\PV_106\2025_09_04\block_015",
    )
)

BEHAVIOR_SAMPLE_BLOCK_PATH = Path(
    os.environ.get(
        "PETS_BEHAVIOR_SAMPLE_BLOCK",
        r"D:\sample_data_for_eye_repo\PV_126\2024_07_18\block_006",
    )
)


def block_ids(block_path: Path) -> dict:
    """``animal_call``, ``experiment_date`` and ``block_num`` from a block path."""
    block_path = Path(block_path)
    return {
        "animal_call": block_path.parents[1].name,
        "experiment_date": block_path.parent.name,
        "block_num": block_path.name.removeprefix("block_"),
    }


@pytest.fixture(scope="session")
def sample_block_ids(sample_block_path: Path) -> dict:
    return block_ids(sample_block_path)


def _sample_block_available() -> bool:
    return (SAMPLE_BLOCK_PATH / "analysis" / "final_sync_df.csv").exists()


@pytest.fixture(scope="session")
def sample_block_path() -> Path:
    if not _sample_block_available():
        pytest.skip(
            f"Sample block not found at {SAMPLE_BLOCK_PATH}; "
            "skipping tests that depend on the reference data."
        )
    return SAMPLE_BLOCK_PATH


@pytest.fixture(scope="session")
def sample_block(sample_block_path: Path):
    """Build a BlockSync for the sample block and load final_sync_df."""
    from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync
    from eye_tracking_system_tools.preprocessing.block_sync_core import (
        load_final_sync_df,
    )

    block = BlockSync(
        **block_ids(sample_block_path),
        path_to_animal_folder=str(sample_block_path.parents[2]),
    )
    load_final_sync_df(block, verbose=False)
    return block


def _behavior_sample_block_available() -> bool:
    try:
        from eye_tracking_system_tools.annotation.preprocessing_gui.tabs.behavior_tab import (
            has_liz_mov,
        )
        from eye_tracking_system_tools.annotation.preprocessing_gui.models import (
            BlockHandle,
        )

        if not BEHAVIOR_SAMPLE_BLOCK_PATH.is_dir():
            return False
        handle = BlockHandle(
            **block_ids(BEHAVIOR_SAMPLE_BLOCK_PATH),
            block_path=BEHAVIOR_SAMPLE_BLOCK_PATH,
            path_to_animal_folder=BEHAVIOR_SAMPLE_BLOCK_PATH.parents[2],
        )
        return has_liz_mov(handle)
    except Exception:
        return False


@pytest.fixture(scope="session")
def behavior_sample_block_path() -> Path:
    if not _behavior_sample_block_available():
        pytest.skip(
            f"Behavior sample block or its lizMov.mat not found at "
            f"{BEHAVIOR_SAMPLE_BLOCK_PATH}; skipping behavior integration tests."
        )
    return BEHAVIOR_SAMPLE_BLOCK_PATH


@pytest.fixture(scope="session")
def behavior_sample_block(behavior_sample_block_path: Path):
    """BlockSync for PV_126 / 2024_07_18 / block_006 (has lizMov.mat)."""
    from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync

    block = BlockSync(
        **block_ids(behavior_sample_block_path),
        path_to_animal_folder=str(behavior_sample_block_path.parents[2]),
    )
    block.block_get_lizard_movement()
    return block


@pytest.fixture(autouse=True)
def _nonblocking_message_boxes(monkeypatch):
    """Make QMessageBox.information/warning/critical return at once.

    Headless (offscreen) runs have nobody to click OK, so a modal box would
    hang the test forever. Boxes that ask a question are left alone.
    """
    try:
        from PyQt6 import QtWidgets
    except Exception:
        return
    ok = QtWidgets.QMessageBox.StandardButton.Ok
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(
            QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: ok)
        )


_the_application = None  # held until the process ends, see qapp_session


@pytest.fixture(scope="session")
def qapp_session():
    """The one QApplication of the whole test run, offscreen when not told otherwise.

    Never make a QApplication in a test or in a fixture of its own. When its
    last reference goes, PyQt destroys every Qt object that Python made, also
    the windows Python still holds. Menus and actions that Qt made for those
    windows (all of pyqtgraph's plot menus) are then dead, but PyQt still has
    them listed by address. A later widget that lands on such an address comes
    back as the dead menu, and the run dies with a segmentation fault or bus
    error in some unrelated test.
    """
    global _the_application
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PyQt6.QtWidgets")

    _the_application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _the_application


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    """Collect garbage after a GUI test, never during one.

    A window a test is done with is full of reference cycles, so it stays until
    the garbage collector runs. Left to itself that is at any moment: also while
    Qt is laying out that same window, or while PyQt is in the middle of making
    a widget for a later test. Both can crash.
    """
    if "qapp_session" not in item.fixturenames:
        return (yield)
    gc.disable()
    try:
        return (yield)
    finally:
        gc.enable()
        gc.collect()
