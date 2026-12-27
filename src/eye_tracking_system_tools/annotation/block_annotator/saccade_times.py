"""When the block's saccades start, counted in a process of its own.

The detector computes for seconds in plain Python. In a thread it would hold up the window, so
``SaccadeCount`` runs this file as a program and reads what it prints.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

MARK = "SACCADE_TIMES "
NO_ANGLES = "no eye angles yet (Kerr step)"


def saccade_times(block_path: Path) -> np.ndarray:
    """From the block's finalized table if it has one, else from the present detector."""
    from eye_tracking_system_tools.analysis.saccade_export import (
        detect_block_saccades,
        has_finalized_saccades,
        read_finalized_saccades,
    )

    path = Path(block_path)
    if has_finalized_saccades(path):
        table = read_finalized_saccades(path).all_saccades
    else:
        number = path.name.removeprefix("block_")
        table = detect_block_saccades(path, path.parents[1].name, number).all_saccades
    if not len(table):
        return np.empty(0)
    # The two eyes of one movement count once.
    both = table["concurrency"] == "concurrent"
    pairs = table[both].groupby("Main")["saccade_on_ms"].min()
    single = table[~both]["saccade_on_ms"]
    return np.sort(np.r_[pairs.to_numpy(float), single.to_numpy(float)])


class SaccadeCount:
    """One run of the program below. ``stop`` may be called from another thread."""

    def __init__(self, block_path: Path):
        self._command = [sys.executable, "-m", __name__, str(block_path)]
        self._process: subprocess.Popen | None = None
        self._stopped = False

    def run(self) -> tuple[np.ndarray | None, str]:
        """(times in ms, "") or (None, why there are none)."""
        if self._stopped:
            return None, "stopped"
        self._process = subprocess.Popen(
            self._command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
        if self._stopped:  # just now, before there was a process to stop
            self._process.kill()
        printed, _ = self._process.communicate()
        for line in printed.splitlines():
            if line.startswith(MARK):
                got = json.loads(line.removeprefix(MARK))
                return (None, got["why"]) if "why" in got else (np.array(got["ms"], float), "")
        return None, "the detector did not finish"

    def stop(self) -> None:
        self._stopped = True
        if self._process is not None and self._process.poll() is None:
            self._process.kill()


def main() -> None:
    try:
        got = {"ms": saccade_times(Path(sys.argv[1])).tolist()}
    except FileNotFoundError:
        got = {"why": NO_ANGLES}
    except Exception as e:  # noqa: BLE001 - the window shows it beside the lanes
        got = {"why": f"{type(e).__name__}: {e}"}
    print(MARK + json.dumps(got))


if __name__ == "__main__":
    main()
