"""OERecording reads .continuous files that end before their last record boundary.

Ported behaviour from 03ae57c (Sep 2026, published code): a file that ends inside the
record marker after the samples keeps that record's samples. A file that ends inside the
samples drops that record (its samples read as 0), and no other window moves.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eye_tracking_system_tools.preprocessing.OERecording import OERecording

SPR = 1024
HEADER = 1024
N_REC = 4


def _reader(n_records: int = N_REC) -> OERecording:
    rec = OERecording.__new__(OERecording)
    rec.dataSamplesPerRecord = SPR
    rec.headerSizeByte = HEADER
    rec.blkCont = {
        "Str": ["ts", "nsamples", "recNum", "data", "recordMarker"],
        "Types": ["int64", "uint16", "uint16", "int16", "uint8"],
        "Repeat": [1, 1, 1, SPR, 10],
    }
    rec.bytesPerRecCont = 8 + 2 + 2 + 2 * SPR + 10
    rec.sample_ms = 1000.0 / 30000.0
    rec.allTimeStamps = np.arange(n_records) * SPR * rec.sample_ms
    return rec


def _write_file(path: Path, rec: OERecording, cut_bytes: int) -> np.ndarray:
    dtype = rec._record_dtype()
    records = np.zeros(N_REC, dtype=dtype)
    samples = (np.arange(N_REC * SPR) % 30000).astype(np.int16).reshape(N_REC, SPR) + 1
    records["data"] = samples
    records["nsamples"] = SPR
    payload = b"\0" * HEADER + records.tobytes()
    path.write_bytes(payload[: len(payload) - cut_bytes])
    return samples.ravel()


@pytest.mark.parametrize("cut_bytes", [0, 4, 10])
def test_marker_cut_keeps_last_record(tmp_path: Path, cut_bytes: int) -> None:
    rec = _reader()
    f = tmp_path / "100_CH1.continuous"
    truth = _write_file(f, rec, cut_bytes)
    starts = np.array([0, 2 * SPR + 100, 3 * SPR, 4 * SPR - 50], dtype=np.int64)
    out = rec._read_windows([f], starts, 50, repress_output=True)[0]
    for w, s in enumerate(starts):
        np.testing.assert_array_equal(out[w], truth[s : s + 50])


def test_data_cut_drops_only_last_record(tmp_path: Path) -> None:
    rec = _reader()
    f = tmp_path / "100_CH1.continuous"
    truth = _write_file(f, rec, cut_bytes=10 + 2 * 7)  # 7 samples short
    starts = np.array([0, 3 * SPR - 25, 3 * SPR + 10], dtype=np.int64)
    out = rec._read_windows([f], starts, 50, repress_output=True)[0]
    np.testing.assert_array_equal(out[0], truth[:50])
    np.testing.assert_array_equal(out[1, :25], truth[3 * SPR - 25 : 3 * SPR])
    assert not out[1, 25:].any()
    assert not out[2].any()


def test_tail_only_window(tmp_path: Path) -> None:
    """A window entirely inside the kept tail record."""
    rec = _reader()
    f = tmp_path / "100_CH1.continuous"
    truth = _write_file(f, rec, cut_bytes=3)
    starts = np.array([3 * SPR + 500], dtype=np.int64)
    out = rec._read_windows([f], starts, 100, repress_output=True)[0]
    np.testing.assert_array_equal(out[0], truth[3 * SPR + 500 : 3 * SPR + 600])
