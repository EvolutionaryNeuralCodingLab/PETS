"""Position QC review: every flagged segment, the original and the proposed ellipse, one choice each.

Reads what ``batch rerun_from_dlc`` writes into its run folder (``position_qc_<eye>_review.json``,
``..._segments.csv``, ``..._corrections.csv``) and keeps the choices in
``position_qc_<eye>_decisions.csv`` beside them. A re-run with ``position_qc: {decisions: <that file>}``
applies them. Nothing here changes the block.

Colours on the eye panel: original fit white, proposed correction green, DLC points yellow (low
likelihood) to blue (high); filled points were used by the fit (above the cutoff), rings were not.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PyQt6 import QtCore, QtGui, QtWidgets

from eye_tracking_system_tools.preprocessing import eye_position_qc as qc

ORIG_COLOR = (255, 255, 255)  # RGB, frames are RGB in the annotator
CORR_COLOR = (60, 255, 60)
DECISION_KEYS = {"1": "original", "2": "corrected", "3": "remove", "0": "pending"}


@dataclass
class QcReview:
    folder: Path
    eye: str
    frame_col: str              # timeline column of this eye in final_sync_df
    block_path: Path
    video: Path | None
    segments: pd.DataFrame
    corrections: pd.DataFrame
    decisions: pd.DataFrame
    decisions_path: Path
    fit: pd.DataFrame | None = None     # the re-run's own fit, every frame (raw video coordinates)
    dlc_csv: Path | None = None
    threshold: float | None = None
    _keypoints: tuple | None = None

    def keypoints(self):
        """``(X, Y, L, cutoff)`` for every DLC body part, read once; None without a DLC csv."""
        if self._keypoints is None and self.dlc_csv is not None and Path(self.dlc_csv).exists():
            _, X, Y, L = qc.read_keypoints(self.dlc_csv)
            self._keypoints = (X, Y, L, self.threshold)
        return self._keypoints

    @property
    def n(self) -> int:
        return len(self.segments)

    def overlay_tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(original, corrected) ellipse tables keyed by ``eye_frame``, in table columns.

        The original is the re-run's fit on every frame when the run saved it; older runs only
        have it around the segments.
        """
        orig, corr = overlay_tables(self.corrections)
        if self.fit is not None:
            orig = self.fit[["eye_frame", *qc.PARAM_COLS]].reset_index(drop=True)
        return orig, corr

    def segment_frames(self, seg_id: int, pad: int | None = None) -> tuple[int, int]:
        """First and last video frame to show for one segment (with its context)."""
        rows = self.corrections[self.corrections["segment_id"] == seg_id]
        if pad is None:
            return int(rows["eye_frame"].min()), int(rows["eye_frame"].max())
        s = self.segments.loc[self.segments["segment_id"] == seg_id].iloc[0]
        return int(s.start_frame) - pad, int(s.end_frame) + pad

    def set_decision(self, seg_id: int, decision: str, note: str | None = None) -> None:
        if decision not in qc.DECISIONS:
            raise ValueError(f"unknown decision {decision!r}")
        i = self.decisions.index[self.decisions["segment_id"] == seg_id][0]
        self.decisions.at[i, "decision"] = decision
        if note is not None:
            self.decisions.at[i, "note"] = note

    def decision(self, seg_id: int) -> str:
        return str(self.decisions.loc[self.decisions["segment_id"] == seg_id, "decision"].iloc[0])

    def counts(self) -> dict[str, int]:
        c = self.decisions["decision"].value_counts()
        return {k: int(c.get(k, 0)) for k in qc.DECISIONS}

    def save(self) -> Path:
        return qc.write_decisions(self.decisions_path, self.decisions)


def load_review(path: Path | str) -> QcReview:
    """Load a review from the run folder or its ``position_qc_<eye>_review.json``."""
    p = Path(path)
    if p.is_dir():
        found = sorted(p.glob("position_qc_*_review.json"))
        if len(found) != 1:
            raise FileNotFoundError(f"expected one position_qc_*_review.json in {p}, found {len(found)}")
        p = found[0]
    meta = json.loads(p.read_text())
    folder = p.parent
    segments = pd.read_csv(folder / meta["segments"])
    corrections = pd.read_csv(folder / meta["corrections"])
    decisions_path = folder / meta["decisions"]
    decisions = qc.read_decisions(decisions_path, segments)
    dlc_csv, threshold = meta.get("dlc_csv"), meta.get("threshold")
    man = folder / "run_manifest.json"
    if (dlc_csv is None or threshold is None) and man.exists():   # runs made before these keys
        counts = json.loads(man.read_text()).get("counts", {})
        dlc_csv = dlc_csv or counts.get("dlc_csv")
        threshold = threshold if threshold is not None else counts.get("threshold")
    fit = None
    if meta.get("fit") and (folder / meta["fit"]).exists():
        fit = pd.read_csv(folder / meta["fit"])
    return QcReview(fit=fit, dlc_csv=Path(dlc_csv) if dlc_csv else None,
                    threshold=float(threshold) if threshold is not None else None,folder=folder, eye=meta["eye"], frame_col=meta["frame_col"],
                    block_path=Path(meta["block_path"]),
                    video=Path(meta["video"]) if meta.get("video") else None,
                    segments=segments, corrections=corrections, decisions=decisions,
                    decisions_path=decisions_path)


def overlay_tables(corrections: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = list(qc.PARAM_COLS)
    c = corrections.drop_duplicates("eye_frame")
    orig = c[["eye_frame", *[f"orig_{k}" for k in cols]]].set_axis(["eye_frame", *cols], axis=1)
    inside = corrections[corrections["in_segment"].astype(bool)].drop_duplicates("eye_frame")
    corr = inside[["eye_frame", *[f"corr_{k}" for k in cols]]].set_axis(["eye_frame", *cols], axis=1)
    return orig.reset_index(drop=True), corr.reset_index(drop=True)


def timeline_index_for_frame(frames: np.ndarray, frame: int) -> int:
    """Timeline row whose eye frame is ``frame``, or the first row after it (nearest available)."""
    f = np.asarray(frames, dtype=float)
    hit = np.flatnonzero(f == frame)
    if len(hit):
        return int(hit[0])
    after = np.flatnonzero(np.nan_to_num(f, nan=-1) > frame)
    return int(after[0]) if len(after) else int(max(0, len(f) - 1))


def segment_label(seg: pd.Series, decision: str) -> str:
    sac = " · near saccade" if bool(seg.get("on_detected_saccade", False)) else ""
    return (f"#{int(seg.segment_id):>3}  frames {int(seg.start_frame)}–{int(seg.end_frame)}  "
            f"jump {float(seg.get('jump_px', np.nan)):.1f}px  "
            f"pts {float(seg.get('min_points', np.nan)):.0f}{sac}   [{decision}]")


class PositionQcPanel(QtWidgets.QWidget):
    """Segment list with one choice per segment; asks the window to seek and loop."""

    seek_frame = QtCore.pyqtSignal(int)            # eye video frame to show
    keypoints_toggled = QtCore.pyqtSignal(bool)
    loop_changed = QtCore.pyqtSignal(object)       # (first_frame, last_frame) or None
    decisions_changed = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._review: QcReview | None = None
        lay = QtWidgets.QVBoxLayout(self)
        self._title = QtWidgets.QLabel("Position QC: no review loaded")
        lay.addWidget(self._title)
        legend = QtWidgets.QLabel("<span style='color:#ffffff; background:#555'>■ original fit</span> &nbsp; "
                                  "<span style='color:#3cff3c'>■ proposed correction</span>")
        lay.addWidget(legend)
        kp = QtWidgets.QHBoxLayout()
        self._show_kp = QtWidgets.QCheckBox("DLC points (K)")
        self._show_kp.setChecked(True)
        self._kp_legend = QtWidgets.QLabel(
            "likelihood <span style='color:#ffe600'>● 0</span> "
            "<span style='color:#80a080'>● 0.5</span> <span style='color:#005aff'>● 1</span>"
            " &nbsp; filled = used by the fit, ring = below cutoff")
        kp.addWidget(self._show_kp)
        kp.addWidget(self._kp_legend, stretch=1)
        lay.addLayout(kp)
        self._show_kp.toggled.connect(self.keypoints_toggled.emit)
        self._list = QtWidgets.QListWidget()
        self._list.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        lay.addWidget(self._list, stretch=1)

        row = QtWidgets.QHBoxLayout()
        self._buttons = {}
        for key, dec in (("1", "original"), ("2", "corrected"), ("3", "remove")):
            b = QtWidgets.QPushButton(f"{key} {dec.capitalize()}")
            b.clicked.connect(lambda _=False, d=dec: self.decide(d))
            row.addWidget(b)
            self._buttons[dec] = b
        lay.addLayout(row)

        row2 = QtWidgets.QHBoxLayout()
        self._prev = QtWidgets.QPushButton("◀ Prev segment (,)")
        self._next = QtWidgets.QPushButton("Next segment (.) ▶")
        self._loop = QtWidgets.QCheckBox("Loop segment")
        self._loop.setChecked(True)
        self._pad = QtWidgets.QSpinBox()
        self._pad.setRange(0, 120)
        self._pad.setValue(10)
        self._pad.setPrefix("± ")
        self._pad.setSuffix(" frames")
        row2.addWidget(self._prev)
        row2.addWidget(self._next)
        row2.addWidget(self._loop)
        row2.addWidget(self._pad)
        lay.addLayout(row2)

        row3 = QtWidgets.QHBoxLayout()
        self._only_pending = QtWidgets.QCheckBox("Next skips decided")
        self._only_pending.setChecked(True)
        self._note = QtWidgets.QLineEdit()
        self._note.setPlaceholderText("note for this segment")
        self._save = QtWidgets.QPushButton("Save decisions")
        row3.addWidget(self._only_pending)
        row3.addWidget(self._note, stretch=1)
        row3.addWidget(self._save)
        lay.addLayout(row3)
        self._counts = QtWidgets.QLabel("")
        lay.addWidget(self._counts)

        self._list.currentRowChanged.connect(self._on_row)
        self._prev.clicked.connect(lambda: self.step(-1))
        self._next.clicked.connect(lambda: self.step(+1))
        self._loop.toggled.connect(lambda _: self._emit_loop())
        self._pad.valueChanged.connect(lambda _: self._emit_loop())
        self._note.editingFinished.connect(self._on_note)
        self._save.clicked.connect(self.save)

    # ------------------------------------------------------------------ state
    def keypoints_shown(self) -> bool:
        return self._show_kp.isChecked()

    def toggle_keypoints(self) -> None:
        self._show_kp.setChecked(not self._show_kp.isChecked())

    @property
    def review(self) -> QcReview | None:
        return self._review

    def set_review(self, review: QcReview) -> None:
        self._review = review
        cut = "" if review.threshold is None else f", cutoff {review.threshold:g}"
        self._title.setText(f"Position QC — {review.eye} eye, {review.n} segments{cut} — {review.folder.name}")
        self._show_kp.setEnabled(review.dlc_csv is not None)
        self._refresh()
        if review.n:
            self._list.setCurrentRow(0)

    def current_segment(self) -> int | None:
        r = self._list.currentRow()
        if self._review is None or r < 0 or r >= self._review.n:
            return None
        return int(self._review.segments.iloc[r]["segment_id"])

    def decide(self, decision: str) -> None:
        seg = self.current_segment()
        if seg is None:
            return
        self._review.set_decision(seg, decision, self._note.text())
        row = self._list.currentRow()
        self._refresh()
        self._list.setCurrentRow(row)
        self.decisions_changed.emit()

    def step(self, delta: int) -> None:
        if self._review is None or not self._review.n:
            return
        r = self._list.currentRow()
        n = self._review.n
        for _ in range(n):
            r = r + delta
            if r < 0 or r >= n:
                return
            seg = int(self._review.segments.iloc[r]["segment_id"])
            if not (self._only_pending.isChecked() and delta > 0) or self._review.decision(seg) == "pending":
                self._list.setCurrentRow(r)
                return

    def save(self) -> Path | None:
        if self._review is None:
            return None
        p = self._review.save()
        self._counts.setText(self._counts_text() + f"   — saved {p.name}")
        return p

    # ------------------------------------------------------------------ internals
    def _counts_text(self) -> str:
        c = self._review.counts()
        return "  ".join(f"{k}: {v}" for k, v in c.items())

    def _refresh(self) -> None:
        rv = self._review
        self._list.blockSignals(True)
        self._list.clear()
        for _, seg in rv.segments.iterrows():
            self._list.addItem(segment_label(seg, rv.decision(int(seg.segment_id))))
        self._list.blockSignals(False)
        self._counts.setText(self._counts_text())

    def _on_row(self, row: int) -> None:
        seg = self.current_segment()
        if seg is None:
            return
        d = self._review.decisions
        self._note.setText(str(d.loc[d["segment_id"] == seg, "note"].iloc[0]))
        first, _ = self._review.segment_frames(seg, self._pad.value())
        self._emit_loop()
        self.seek_frame.emit(first)

    def _on_note(self) -> None:
        seg = self.current_segment()
        if seg is not None:
            self._review.set_decision(seg, self._review.decision(seg), self._note.text())

    def _emit_loop(self) -> None:
        seg = self.current_segment()
        if seg is None or not self._loop.isChecked():
            self.loop_changed.emit(None)
        else:
            self.loop_changed.emit(self._review.segment_frames(seg, self._pad.value()))
