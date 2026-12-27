"""Video panel: cv2 capture, LRU cache, flip, ellipse overlay."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PyQt6 import QtCore, QtGui, QtWidgets


MISSING_TEXT = "missing frame"
CACHE_LIMIT = 32
# Forward steps within this range use read(); larger jumps use CAP_PROP_POS_FRAMES.
MAX_SEQUENTIAL_ADVANCE = 8


class VideoReader:
    """OpenCV video reader with LRU cache and sequential read() when possible."""

    def __init__(
        self,
        path: Path | str | None,
        *,
        max_sequential_advance: int | None = None,
    ):
        self.path = Path(path) if path else None
        self._cap: cv2.VideoCapture | None = None
        self._nframes = 0
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        # Index of the frame the next read() would return; None if unknown.
        self._next_frame: int | None = None
        self._max_sequential_advance = (
            MAX_SEQUENTIAL_ADVANCE
            if max_sequential_advance is None
            else max(0, int(max_sequential_advance))
        )
        if self.path and self.path.exists():
            self._cap = cv2.VideoCapture(str(self.path))
            self._nframes = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cache.clear()
        self._next_frame = None

    @property
    def nframes(self) -> int:
        return self._nframes

    def _store_frame(self, frame_idx: int, rgb: np.ndarray) -> np.ndarray:
        self._cache[frame_idx] = rgb
        if len(self._cache) > CACHE_LIMIT:
            self._cache.popitem(last=False)
        return rgb

    def _decode_bgr(self, frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _read_bgr_frame(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return frame

    def _seek_and_read(self, frame_idx: int) -> np.ndarray | None:
        if self._cap is None:
            return None
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        bgr = self._read_bgr_frame()
        if bgr is None:
            self._next_frame = None
            return None
        self._next_frame = frame_idx + 1
        return self._store_frame(frame_idx, self._decode_bgr(bgr))

    def _read_sequential_to(self, frame_idx: int) -> np.ndarray | None:
        """Advance with read() until frame_idx; assumes frame_idx >= _next_frame."""
        assert self._cap is not None and self._next_frame is not None
        steps = frame_idx - self._next_frame
        bgr = None
        for _ in range(steps):
            bgr = self._read_bgr_frame()
            if bgr is None:
                self._next_frame = None
                return self._seek_and_read(frame_idx)
            self._next_frame += 1
        bgr = self._read_bgr_frame()
        if bgr is None:
            self._next_frame = None
            return self._seek_and_read(frame_idx)
        self._next_frame = frame_idx + 1
        return self._store_frame(frame_idx, self._decode_bgr(bgr))

    def read_frame(self, frame_idx: int | None) -> np.ndarray | None:
        if self._cap is None or frame_idx is None:
            return None
        frame_idx = int(frame_idx)
        if frame_idx < 0 or (self._nframes > 0 and frame_idx >= self._nframes):
            return None
        if frame_idx in self._cache:
            self._cache.move_to_end(frame_idx)
            # Capture position no longer reliable after a cache-only hit.
            if self._next_frame is not None and self._next_frame != frame_idx + 1:
                self._next_frame = None
            return self._cache[frame_idx]

        if self._next_frame is not None and frame_idx >= self._next_frame:
            advance = frame_idx - self._next_frame
            if advance <= self._max_sequential_advance:
                return self._read_sequential_to(frame_idx)

        return self._seek_and_read(frame_idx)


def apply_display_transforms(
    arr: np.ndarray,
    *,
    ellipse_df: pd.DataFrame | None = None,
    frame_col: str = "L_eye_frame",
    frame_idx: int | None = None,
    show_annotations: bool = False,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    saccade_active: bool = False,
    saccade_circle_radius: int = 18,
    saccade_circle_margin: int = 28,
    saccade_circle_thickness: int = 2,
    extra_overlays: list | None = None,
    keypoints=None,
) -> np.ndarray:
    """
    Build display image: ellipse overlay on raw frame coords, then display-only flips.
    Optional green corner circle marks an active saccade on this eye panel.
    ``extra_overlays``: ``(df, frame_col, rgb_color)`` tables drawn after the annotation ellipse
    (the Position QC review draws the original and the proposed ellipse this way).
    """
    out = arr
    if show_annotations and frame_idx is not None:
        out = draw_ellipse_overlay(out, ellipse_df, frame_col, int(frame_idx))
    if extra_overlays and frame_idx is not None:
        for df, col, color in extra_overlays:
            out = draw_ellipse_overlay(out, df, col, int(frame_idx), color=color, thickness=1)
    if keypoints is not None and frame_idx is not None:
        out = draw_keypoints(out, keypoints, int(frame_idx))
    if saccade_active:
        out = draw_saccade_circle(
            out,
            radius=saccade_circle_radius,
            margin=saccade_circle_margin,
            thickness=saccade_circle_thickness,
        )
    if flip_horizontal:
        out = cv2.flip(out, 1)
    if flip_vertical:
        out = cv2.flip(out, 0)
    return out


def draw_ellipse_overlay(
    frame: np.ndarray,
    df: pd.DataFrame | None,
    frame_col: str,
    frame_idx: int,
    *,
    color: tuple[int, int, int] = (0, 255, 0),
    column_suffix: str = "",
    phi_unit: str = "radians",
    thickness: int = 2,
    ellipse_geometry_version: int | None = None,
) -> np.ndarray:
    """Draw one ellipse from an eye table onto ``frame``.

    Table ``phi`` is stored in radians (``LsqEllipse.as_parameters`` and
    ``project_circle``). OpenCV wants degrees, so the default converts.
    ``column_suffix="refined"`` reads ``center_x_refined`` etc. and draws
    nothing if those columns are missing or NaN (no fallback to original).
    When ``ellipse_geometry_version`` is given it overrides ``phi_unit``
    (version 2 stores radians; legacy version 1 passes ``phi`` through).
    """
    if df is None or frame_col not in df.columns:
        return frame
    mask = df[frame_col] == frame_idx
    if not mask.any():
        return frame
    row = df.loc[mask].iloc[0]
    suffix = f"_{column_suffix}" if column_suffix else ""

    def _col(base: str):
        key = f"{base}{suffix}"
        if suffix and key not in row.index:
            return None
        return row.get(key) if suffix else row.get(base)

    cx, cy = _col("center_x"), _col("center_y")
    w_raw, h_raw, phi_raw = _col("width"), _col("height"), _col("phi")
    if any(v is None or pd.isna(v) for v in (cx, cy, w_raw, h_raw)):
        return frame
    if phi_raw is None or pd.isna(phi_raw):
        phi_raw = 0.0  # the pipeline leaves phi NaN for near-circles: orientation does not matter
    out = frame.copy()
    x = int(round(float(cx)))
    y = int(round(float(cy)))
    w = max(int(w_raw), 1)
    h = max(int(h_raw), 1)
    phi = float(phi_raw)
    if ellipse_geometry_version is not None:
        from eye_tracking_system_tools.preprocessing.ellipse_overlay import (
            phi_to_opencv_degrees,
        )

        phi = phi_to_opencv_degrees(phi, ellipse_geometry_version=ellipse_geometry_version)
    elif str(phi_unit).strip().lower() == "radians":
        phi = float(np.degrees(phi))
    cv2.ellipse(out, (x, y), (w, h), phi, 0, 360, tuple(int(c) for c in color), int(thickness))
    return out


LOW_LIKELIHOOD_RGB = (255, 230, 0)    # yellow
HIGH_LIKELIHOOD_RGB = (0, 90, 255)    # blue


def likelihood_rgb(p: float) -> tuple[int, int, int]:
    """Yellow at likelihood 0, blue at 1, straight in between."""
    t = float(np.clip(p, 0.0, 1.0)) if np.isfinite(p) else 0.0
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(LOW_LIKELIHOOD_RGB, HIGH_LIKELIHOOD_RGB))


def draw_keypoints(frame: np.ndarray, keypoints, frame_idx: int, *, radius: int = 3) -> np.ndarray:
    """DLC points of one video frame, coloured by likelihood.

    ``keypoints`` is ``(X, Y, L, cutoff)`` with rows = video frames. Points above ``cutoff`` (the
    ones the fit used) are filled; points at or below it are drawn as rings.
    """
    X, Y, L, cutoff = keypoints
    if frame_idx < 0 or frame_idx >= len(L):
        return frame
    out = frame.copy()
    for x, y, p in zip(X[frame_idx], Y[frame_idx], L[frame_idx]):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        used = cutoff is None or (np.isfinite(p) and p > cutoff)
        cv2.circle(out, (int(round(x)), int(round(y))), radius, likelihood_rgb(p),
                   -1 if used else 1, cv2.LINE_AA)
    return out


def draw_gaze_line(
    frame: np.ndarray,
    df: pd.DataFrame | None,
    frame_col: str,
    frame_idx: int,
    *,
    color: tuple[int, int, int] = (0, 200, 255),
    length: int = 40,
) -> np.ndarray:
    """Draw a short line from the ellipse centre along ``(c_nx, c_ny)``."""
    if df is None or frame_col not in df.columns:
        return frame
    if "c_nx" not in df.columns or "c_ny" not in df.columns:
        return frame
    mask = df[frame_col] == frame_idx
    if not mask.any():
        return frame
    row = df.loc[mask].iloc[0]
    cx, cy = row.get("center_x"), row.get("center_y")
    nx, ny = row.get("c_nx"), row.get("c_ny")
    if pd.isna(cx) or pd.isna(cy) or pd.isna(nx) or pd.isna(ny):
        return frame
    out = frame.copy()
    x0 = int(round(float(cx)))
    y0 = int(round(float(cy)))
    x1 = int(round(x0 + float(length) * float(nx)))
    y1 = int(round(y0 + float(length) * float(ny)))
    cv2.line(out, (x0, y0), (x1, y1), tuple(int(c) for c in color), 2, cv2.LINE_AA)
    return out


def draw_saccade_circle(
    frame: np.ndarray,
    *,
    radius: int = 18,
    margin: int = 28,
    thickness: int = 2,
) -> np.ndarray:
    """Filled green corner circle (verification-notebook style) for active saccades."""
    if frame is None or frame.size == 0:
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    cx = max(0, min(int(margin), w - 1))
    cy = max(0, min(int(margin), h - 1))
    r = max(1, int(radius))
    # Outline then fill so the marker stays visible on bright/dark pupils.
    cv2.circle(out, (cx, cy), r, (0, 255, 0), max(1, int(thickness)), cv2.LINE_AA)
    cv2.circle(out, (cx, cy), max(1, r - 3), (0, 255, 0), -1, cv2.LINE_AA)
    return out


def _qimage_format(name: str) -> int:
    """PyQt6 uses QImage.Format.Format_*; older bindings used QImage.Format_*."""
    fmt_enum = QtGui.QImage.Format
    value = getattr(fmt_enum, f"Format_{name}", None)
    if value is not None:
        return value
    legacy = getattr(QtGui.QImage, f"Format_{name}", None)
    if legacy is not None:
        return legacy
    raise AttributeError(f"No QImage format constant for {name}")


def numpy_array_to_qimage(arr: np.ndarray) -> QtGui.QImage:
    """Like numpy_rgb_to_qpixmap but returns QImage (thread-safe)."""
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    h, w, c = arr.shape
    arr = np.ascontiguousarray(arr)
    fmt = _qimage_format("RGBA8888") if c == 4 else _qimage_format("RGB888")
    bytes_per_line = int(arr.strides[0])
    return QtGui.QImage(arr.data, w, h, bytes_per_line, fmt).copy()


def numpy_rgb_to_qpixmap(arr: np.ndarray | None) -> QtGui.QPixmap:
    if arr is None:
        return QtGui.QPixmap()
    return QtGui.QPixmap.fromImage(numpy_array_to_qimage(arr))


def missing_frame_pixmap(width: int = 320, height: int = 240) -> QtGui.QPixmap:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    pix = numpy_rgb_to_qpixmap(img)
    return pix


class VideoPanel(QtWidgets.QWidget):
    """Single video display with optional title and controls hook."""

    def __init__(
        self,
        title: str = "",
        *,
        min_width: int = 200,
        min_height: int = 150,
        compact: bool = False,
        parent=None,
    ):
        """``compact``: no margins and no frame number, and the video fills the space it has,
        at the screen's full sharpness (Retina and other high-density screens)."""
        super().__init__(parent)
        self._compact = bool(compact)
        self._reader = VideoReader(None)
        self._flip_h = False
        self._flip_v = False
        self._show_annotations = False
        self._ellipse_df: pd.DataFrame | None = None
        self._frame_col = "L_eye_frame"
        self._saccade_active = False
        self._max_display_width = 0
        self._max_display_height = 0
        self._no_upscale = not self._compact
        self._pixel_ratio = 1.0
        self._fast_scale = False
        self._last_frame_idx: int | None = None
        self._extra_overlays: list = []
        self._keypoints = None

        layout = QtWidgets.QVBoxLayout(self)
        self._title = QtWidgets.QLabel(title)
        self._title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._label = QtWidgets.QLabel()
        self._label.setMinimumSize(min_width, min_height)
        self._label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._label.setStyleSheet("background-color: black; color: white;")
        self._label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self._info = QtWidgets.QLabel("")
        layout.addWidget(self._title)
        layout.addWidget(self._label, stretch=1)
        layout.addWidget(self._info)
        if self._compact:
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(2)
            self._title.setVisible(bool(title))
            self._info.hide()

    def set_video(self, path: Path | str | None) -> None:
        self._reader.close()
        self._reader = VideoReader(path)
        self._label.clear()

    def set_ellipse_data(
        self, df: pd.DataFrame | None, frame_col: str = "L_eye_frame"
    ) -> None:
        self._ellipse_df = df
        self._frame_col = frame_col

    def set_extra_overlays(self, overlays: list | None) -> None:
        """``(df, frame_col, rgb_color)`` ellipse tables to draw on every frame (None clears)."""
        self._extra_overlays = list(overlays or [])

    def set_keypoints(self, keypoints) -> None:
        """``(X, Y, L, cutoff)`` DLC points per video frame, or None to hide them."""
        self._keypoints = keypoints

    def set_flip_horizontal(self, enabled: bool) -> None:
        self._flip_h = bool(enabled)

    def set_flip_vertical(self, enabled: bool) -> None:
        self._flip_v = bool(enabled)

    def set_show_annotations(self, enabled: bool) -> None:
        self._show_annotations = bool(enabled)

    def set_saccade_active(self, active: bool) -> None:
        """Show/hide the green corner circle for an active saccade on this eye."""
        self._saccade_active = bool(active)

    def set_fast_scale(self, enabled: bool) -> None:
        """Use fast (nearest) scaling during playback; smooth when paused."""
        self._fast_scale = bool(enabled)

    def set_display_limits(
        self,
        max_width: int = 0,
        max_height: int = 0,
        *,
        no_upscale: bool | None = None,
    ) -> None:
        """Cap display size in pixels (0 = no cap beyond label/splitter size)."""
        self._max_display_width = max(0, int(max_width))
        self._max_display_height = max(0, int(max_height))
        self._no_upscale = not self._compact if no_upscale is None else bool(no_upscale)
        if self._last_frame_idx is not None:
            self.show_frame(self._last_frame_idx, self._info.text())

    def _target_qsize(self, source_width: int, source_height: int) -> QtCore.QSize:
        label_sz = self._label.size()
        w, h = label_sz.width(), label_sz.height()
        if self._max_display_width > 0:
            w = min(w, self._max_display_width)
        if self._max_display_height > 0:
            h = min(h, self._max_display_height)
        w, h = int(w * self._pixel_ratio), int(h * self._pixel_ratio)
        if self._no_upscale:
            w = min(w, source_width)
            h = min(h, source_height)
        return QtCore.QSize(max(1, w), max(1, h))

    def compute_target_size_upper_bound(self) -> QtCore.QSize:
        """GUI-thread upper bound for scaled frame (label + display limits)."""
        label_sz = self._label.size()
        w, h = label_sz.width(), label_sz.height()
        if self._max_display_width > 0:
            w = min(w, self._max_display_width)
        if self._max_display_height > 0:
            h = min(h, self._max_display_height)
        return QtCore.QSize(max(1, w), max(1, h))

    def _apply_no_upscale(
        self, target: QtCore.QSize, source_width: int, source_height: int
    ) -> QtCore.QSize:
        if not self._no_upscale:
            return target
        return QtCore.QSize(
            min(target.width(), source_width),
            min(target.height(), source_height),
        )

    def _scale_mode(self, *, fast_scale: bool) -> QtCore.Qt.TransformationMode:
        if fast_scale:
            return QtCore.Qt.TransformationMode.FastTransformation
        return QtCore.Qt.TransformationMode.SmoothTransformation

    def prepare_frame(
        self,
        frame_idx: int | None,
        target_size: QtCore.QSize | None = None,
        *,
        fast_scale: bool = False,
    ) -> QtGui.QImage | None:
        """Decode + transform + scale to QImage. Thread-safe (no QPixmap, no widget access)."""
        arr = self._reader.read_frame(frame_idx)
        if arr is None:
            return None
        arr = apply_display_transforms(
            arr,
            ellipse_df=self._ellipse_df,
            frame_col=self._frame_col,
            frame_idx=frame_idx,
            show_annotations=self._show_annotations,
            flip_horizontal=self._flip_h,
            flip_vertical=self._flip_v,
            saccade_active=self._saccade_active,
            extra_overlays=self._extra_overlays,
            keypoints=self._keypoints,
        )
        qimg = numpy_array_to_qimage(arr)
        if target_size is None:
            target_size = self._target_qsize(arr.shape[1], arr.shape[0])
        else:
            target_size = self._apply_no_upscale(
                target_size, arr.shape[1], arr.shape[0]
            )
        return qimg.scaled(
            target_size,
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            self._scale_mode(fast_scale=fast_scale),
        )

    def display_image(self, qimg: QtGui.QImage | None, info: str = "") -> None:
        """GUI-thread only: convert QImage to QPixmap and paint."""
        self._info.setText(info)
        if qimg is None:
            self._label.setPixmap(QtGui.QPixmap())
            self._label.setText(MISSING_TEXT)
            return
        pix = QtGui.QPixmap.fromImage(qimg)
        pix.setDevicePixelRatio(self._pixel_ratio)
        self._label.setText("")
        self._label.setPixmap(pix)

    def show_frame(self, frame_idx: int | None, info: str = "") -> None:
        self.set_frame(frame_idx)
        self.display_image(self.render_frame(), info)

    def set_frame(self, frame_idx: int | None) -> None:
        """Choose the frame for ``render_frame`` (GUI thread)."""
        self._last_frame_idx = frame_idx
        if self._compact:
            self._pixel_ratio = self.devicePixelRatioF()

    def render_frame(self) -> QtGui.QImage | None:
        """The chosen frame, ready for ``display_image``. May run in another thread while the GUI
        thread waits for it."""
        return self.prepare_frame(self._last_frame_idx, fast_scale=self._fast_scale)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._last_frame_idx is not None and self._label.text() != MISSING_TEXT:
            self.show_frame(self._last_frame_idx, self._info.text())
