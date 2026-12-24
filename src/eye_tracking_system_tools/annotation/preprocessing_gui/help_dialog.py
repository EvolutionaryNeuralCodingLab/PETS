"""Help → Manual: a browsable, always-closable window over ``manual.md``.

The manual is one Markdown file next to this module. Every ``## `` heading is
one topic. The window lists the topics on the left (with a filter box) and
shows one topic at a time on the right, so it never grows with the text.

It is sized to fit the screen it opens on, can be resized, closes with the
Close button or Esc, and does not block the main window while open.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PyQt6 import QtCore, QtGui, QtWidgets

MANUAL_PATH = Path(__file__).with_name("manual.md")

# Largest size the window opens at, and the share of the screen it may use.
_PREFERRED_SIZE = (960, 640)
_MAX_SCREEN_FRACTION = 0.85


@dataclass(frozen=True)
class HelpTopic:
    title: str
    body: str  # Markdown, without the topic heading


def load_topics(path: Path = MANUAL_PATH) -> list[HelpTopic]:
    """Split the manual into topics at each ``## `` heading."""
    topics: list[HelpTopic] = []
    title: str | None = None
    body: list[str] = []
    in_code = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("## "):
            if title is not None:
                topics.append(HelpTopic(title, "\n".join(body).strip()))
            title, body = line[3:].strip(), []
        elif title is not None:
            body.append(line)
    if title is not None:
        topics.append(HelpTopic(title, "\n".join(body).strip()))
    return topics


def fitted_size(available: QtCore.QRect) -> QtCore.QSize:
    """Preferred size, shrunk to fit inside ``available`` with a margin."""
    w = min(_PREFERRED_SIZE[0], int(available.width() * _MAX_SCREEN_FRACTION))
    h = min(_PREFERRED_SIZE[1], int(available.height() * _MAX_SCREEN_FRACTION))
    return QtCore.QSize(max(w, 320), max(h, 240))


class HelpDialog(QtWidgets.QDialog):
    """Topic list + reader. Non-modal; one instance is reused by the window."""

    def __init__(self, parent: QtWidgets.QWidget | None = None, topics=None):
        super().__init__(parent)
        self.setWindowTitle("Preprocessing GUI - Manual")
        self.setModal(False)
        self.setSizeGripEnabled(True)
        self.setMinimumSize(320, 240)
        self._topics = list(topics) if topics is not None else load_topics()

        self._filter = QtWidgets.QLineEdit()
        self._filter.setPlaceholderText("Search the manual…")
        self._filter.setClearButtonEnabled(True)
        self._filter.textChanged.connect(self._apply_filter)

        self._list = QtWidgets.QListWidget()
        for topic in self._topics:
            self._list.addItem(topic.title)
        self._list.currentRowChanged.connect(self._show_row)

        left = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self._filter)
        left_layout.addWidget(self._list, stretch=1)

        self._reader = QtWidgets.QTextBrowser()
        self._reader.setOpenExternalLinks(True)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self._reader)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([220, 700])
        splitter.setChildrenCollapsible(False)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.close)
        self._close_button = buttons.button(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(splitter, stretch=1)
        layout.addWidget(buttons)

        if self._topics:
            self._list.setCurrentRow(0)

    # --- topics -------------------------------------------------------

    def topic_titles(self) -> list[str]:
        return [t.title for t in self._topics]

    def current_title(self) -> str | None:
        item = self._list.currentItem()
        return item.text() if item is not None else None

    def show_topic(self, title: str) -> bool:
        """Select the topic called ``title``; return False if there is none."""
        self._filter.clear()
        for row, topic in enumerate(self._topics):
            if topic.title == title:
                self._list.setCurrentRow(row)
                return True
        return False

    def _show_row(self, row: int) -> None:
        if not 0 <= row < len(self._topics):
            return
        topic = self._topics[row]
        self._reader.setMarkdown(f"## {topic.title}\n\n{topic.body}")
        self._reader.verticalScrollBar().setValue(0)

    def _apply_filter(self, text: str) -> None:
        needle = text.strip().lower()
        first_visible = -1
        for row, topic in enumerate(self._topics):
            hit = not needle or needle in topic.title.lower() or needle in topic.body.lower()
            self._list.item(row).setHidden(not hit)
            if hit and first_visible < 0:
                first_visible = row
        current = self._list.currentRow()
        if first_visible >= 0 and (current < 0 or self._list.item(current).isHidden()):
            self._list.setCurrentRow(first_visible)

    # --- placement ----------------------------------------------------

    def _available(self) -> QtCore.QRect | None:
        anchor = self.parentWidget()
        screen = (anchor.screen() if anchor is not None else None) or self.screen()
        if screen is None:
            screen = QtGui.QGuiApplication.primaryScreen()
        return screen.availableGeometry() if screen is not None else None

    def place_on_screen(self) -> None:
        """Size to fit the screen it opens on, centred on the main window."""
        available = self._available()
        if available is None:
            return
        size = fitted_size(available)
        self.setMaximumSize(available.size())
        self.resize(size)
        anchor = self.parentWidget()
        center = (
            anchor.frameGeometry().center() if anchor is not None else available.center()
        )
        self.move(center.x() - size.width() // 2, center.y() - size.height() // 2)
        self.keep_on_screen()

    def keep_on_screen(self) -> None:
        """Move (and if needed shrink) so the whole frame, title bar included, is visible."""
        available = self._available()
        if available is None:
            return
        frame = self.frameGeometry()
        extra_w = frame.width() - self.width()
        extra_h = frame.height() - self.height()
        if frame.width() > available.width() or frame.height() > available.height():
            self.resize(
                min(self.width(), available.width() - extra_w),
                min(self.height(), available.height() - extra_h),
            )
            frame = self.frameGeometry()
        x = min(max(frame.x(), available.x()), available.x() + available.width() - frame.width())
        y = min(max(frame.y(), available.y()), available.y() + available.height() - frame.height())
        if (x, y) != (frame.x(), frame.y()):
            self.move(x, y)  # move() places the frame's top-left corner

    def open_at(self, title: str | None = None) -> None:
        """Show (or bring forward) the window, optionally at a topic."""
        if title:
            self.show_topic(title)
        first = not self.isVisible()
        if first:
            self.place_on_screen()
        self.show()
        if first:
            self.keep_on_screen()  # the frame size is known only once shown
        self.raise_()
        self.activateWindow()
