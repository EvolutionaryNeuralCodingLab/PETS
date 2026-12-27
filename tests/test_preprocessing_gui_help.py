"""Help → Manual: topics cover every tab, and the window never traps the user."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtCore = pytest.importorskip("PyQt6.QtCore")
QtWidgets = pytest.importorskip("PyQt6.QtWidgets")
QtTest = pytest.importorskip("PyQt6.QtTest")

from eye_tracking_system_tools.annotation.preprocessing_gui import help_dialog  # noqa: E402
from eye_tracking_system_tools.annotation.preprocessing_gui.help_dialog import (  # noqa: E402
    HelpDialog,
    fitted_size,
    load_topics,
)
from eye_tracking_system_tools.annotation.preprocessing_gui import tabs  # noqa: E402

STABLE_LABELS = [
    "Sync",
    "Verify",
    "Kerr",
    "Calibration",
    "Data Exploration",
    "Saccades",
    "Behavior",
    "Sync-free",
]


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


# --- the manual -------------------------------------------------------------


def test_manual_has_a_topic_per_stable_tab():
    titles = [t.title for t in load_topics()]
    assert titles[0] == "Start here"
    for label in STABLE_LABELS:
        assert label in titles, f"manual has no topic for the {label} tab"
    assert len(titles) == len(set(titles)), "topic titles must be unique"


def test_every_topic_has_text_and_short_enough():
    for topic in load_topics():
        assert topic.body.strip(), f"topic {topic.title!r} is empty"
        assert len(topic.body.splitlines()) < 60, f"topic {topic.title!r} is too long"


def test_headings_inside_code_blocks_do_not_split_topics(tmp_path):
    md = tmp_path / "m.md"
    md.write_text("# T\n\n## One\n\n```\n## not a heading\n```\n\n## Two\n\ntext\n")
    topics = load_topics(md)
    assert [t.title for t in topics] == ["One", "Two"]
    assert "## not a heading" in topics[0].body


def test_stable_tabs_match_the_manual():
    assert [c.tab_label for c in tabs.tab_classes() if not _is_experimental(c)] == STABLE_LABELS


def _is_experimental(cls) -> bool:
    return cls.__name__ in {s["name"] for s in tabs.experimental_tab_specs()}


# --- sizing -----------------------------------------------------------------


@pytest.mark.parametrize(
    "screen",
    [(1280, 720), (1024, 600), (800, 480), (640, 400), (3840, 2160)],
)
def test_fitted_size_always_fits_the_screen(screen):
    available = QtCore.QRect(0, 0, *screen)
    size = fitted_size(available)
    assert size.width() <= max(available.width(), 320)
    assert size.height() <= max(available.height(), 240)
    assert size.width() <= 960 and size.height() <= 640


def test_dialog_frame_and_close_button_stay_on_screen(qapp):
    parent = QtWidgets.QMainWindow()
    parent.resize(2000, 1500)  # bigger than the (offscreen) screen
    parent.show()
    dlg = HelpDialog(parent)
    dlg.open_at("Sync")
    qapp.processEvents()
    available = dlg.screen().availableGeometry()
    assert available.contains(dlg.frameGeometry()), (dlg.frameGeometry(), available)
    button = dlg._close_button
    assert button.isVisible()
    top_left = button.mapTo(dlg, QtCore.QPoint(0, 0))
    assert dlg.rect().contains(QtCore.QRect(top_left, button.size()))
    dlg.close()
    parent.close()


# --- behaviour --------------------------------------------------------------


def test_dialog_is_not_modal_and_closes_with_button_and_escape(qapp):
    dlg = HelpDialog()
    dlg.open_at()
    qapp.processEvents()
    assert not dlg.isModal()
    assert QtWidgets.QApplication.activeModalWidget() is None
    dlg._close_button.click()
    qapp.processEvents()
    assert not dlg.isVisible()

    dlg.open_at()
    qapp.processEvents()
    QtTest.QTest.keyClick(dlg, QtCore.Qt.Key.Key_Escape)
    qapp.processEvents()
    assert not dlg.isVisible()


def test_topics_are_browsable_and_searchable(qapp):
    dlg = HelpDialog()
    assert dlg.show_topic("Kerr")
    assert dlg.current_title() == "Kerr"
    assert "Kerr" in dlg._reader.toPlainText()
    assert not dlg.show_topic("No such topic")

    dlg._filter.setText("lizMov")
    visible = [
        dlg._list.item(i).text()
        for i in range(dlg._list.count())
        if not dlg._list.item(i).isHidden()
    ]
    assert "Behavior" in visible
    assert "Kerr" not in visible
    assert dlg.current_title() in visible
    dlg._filter.clear()
    assert all(not dlg._list.item(i).isHidden() for i in range(dlg._list.count()))


def test_reopening_reuses_size_and_keeps_topic(qapp):
    dlg = HelpDialog()
    dlg.open_at("Saccades")
    qapp.processEvents()
    dlg.resize(500, 400)
    dlg.open_at()  # already open: brought forward, not resized or reset
    assert dlg.size() == QtCore.QSize(500, 400)
    assert dlg.current_title() == "Saccades"
    dlg.close()


# --- experimental slot ------------------------------------------------------


def test_without_experimental_file_only_stable_tabs(monkeypatch):
    monkeypatch.setattr(tabs, "experimental_tab_specs", lambda: ())
    assert [c.tab_label for c in tabs.tab_classes()] == STABLE_LABELS


def test_experimental_tab_is_inserted_after_its_anchor(monkeypatch):
    spec = {"name": "KerrTab", "module": ".kerr_tab", "after": "calibration", "upstream": ()}
    monkeypatch.setattr(tabs, "experimental_tab_specs", lambda: (spec,))
    labels = [c.tab_label for c in tabs.tab_classes()]
    # A stable class stands in for an experimental one: it appears a second time.
    assert labels.count("Kerr") == 2
    assert labels[labels.index("Calibration") + 1] == "Kerr"


def test_manual_path_is_shipped_next_to_module():
    assert help_dialog.MANUAL_PATH.is_file()
