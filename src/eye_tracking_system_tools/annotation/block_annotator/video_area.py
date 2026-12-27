"""The videos: both eyes on top, the arena below."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from PyQt6 import QtCore, QtWidgets

from eye_tracking_system_tools.annotation.shared.video_widget import VideoPanel


class VideoArea(QtWidgets.QSplitter):
    """Left eye on the left and right eye on the right, until **Swap eyes** is pressed.

    Swapping only changes where an eye is shown: ``left`` is always the left eye.
    The line between the eyes and the arena can be dragged.
    """

    swapped_changed = QtCore.pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(QtCore.Qt.Orientation.Vertical, parent)
        self._readers = ThreadPoolExecutor(3, thread_name_prefix="video")
        self.left = VideoPanel("Left eye", min_width=160, min_height=90, compact=True)
        self.right = VideoPanel("Right eye", min_width=160, min_height=90, compact=True)
        self.arena = VideoPanel("", min_width=240, min_height=120, compact=True)

        eyes = QtWidgets.QWidget()
        self._eyes = QtWidgets.QHBoxLayout(eyes)
        self._eyes.setContentsMargins(0, 0, 0, 0)
        self._eyes.setSpacing(6)
        self._eyes.addWidget(self.left, stretch=1)
        self._eyes.addWidget(self.right, stretch=1)

        self.arena_combo = QtWidgets.QComboBox()
        self.arena_combo.setToolTip("Which arena camera to show")
        self.swap_button = QtWidgets.QPushButton("⇄ Swap eyes")
        self.swap_button.setCheckable(True)
        self.swap_button.setToolTip("Show the left eye on the right side, and the right eye on the left")
        self.swap_button.toggled.connect(self.set_swapped)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(QtWidgets.QLabel("Arena camera:"))
        bar.addWidget(self.arena_combo)
        bar.addStretch(1)
        bar.addWidget(self.swap_button)

        lower = QtWidgets.QWidget()
        lower_layout = QtWidgets.QVBoxLayout(lower)
        lower_layout.setContentsMargins(0, 0, 0, 0)
        lower_layout.setSpacing(4)
        lower_layout.addLayout(bar)
        lower_layout.addWidget(self.arena, stretch=1)

        self.addWidget(eyes)
        self.addWidget(lower)
        self.setChildrenCollapsible(False)
        self.reset_sizes()

    def panels(self) -> tuple[VideoPanel, VideoPanel, VideoPanel]:
        return self.arena, self.left, self.right

    def show_frames(self, frames, *, fast: bool) -> None:
        """Show one frame per panel (in the order of ``panels``). The videos are read at the same
        time, so a jump takes as long as the slowest of them and not as long as all together."""
        panels = self.panels()
        for panel, frame in zip(panels, frames):
            panel.set_fast_scale(fast)
            panel.set_frame(frame)
        for panel, image in zip(panels, self._readers.map(VideoPanel.render_frame, panels)):
            panel.display_image(image)

    def eye(self, side: str) -> VideoPanel:
        return self.left if side == "left" else self.right

    @property
    def swapped(self) -> bool:
        return self._eyes.indexOf(self.left) > self._eyes.indexOf(self.right)

    def set_swapped(self, swapped: bool) -> None:
        swapped = bool(swapped)
        self.swap_button.setChecked(swapped)
        if swapped == self.swapped:
            return
        self._eyes.removeWidget(self.left)
        self._eyes.insertWidget(1 if swapped else 0, self.left, stretch=1)
        self.swapped_changed.emit(swapped)

    def reset_sizes(self) -> None:
        self.setStretchFactor(0, 2)
        self.setStretchFactor(1, 3)
        self.setSizes([400, 600])
