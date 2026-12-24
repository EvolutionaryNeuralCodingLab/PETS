"""Where a block's files are, and where results go.

A block is ``<experiments>/<animal>/<date>/block_<NNN>/`` (the PETS layout). All times in this
package are on the block's ``ms_axis`` from ``analysis/final_sync_df.csv``: Open Ephys sample
(counted from the recording's first sample) / 20, so LFP sample k at 1 kHz is ms k.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path


class AnalysisError(RuntimeError):
    """Missing or inconsistent input; nothing was written."""


@dataclass(frozen=True)
class Block:
    root: Path      # experiments root, e.g. /Volumes/Data/Nimrod/experiments
    animal: str
    date: str       # folder name, e.g. 2026_12_03
    block: str      # "013"

    @property
    def path(self) -> Path:
        return Path(self.root) / self.animal / self.date / f"block_{self.block}"

    @property
    def analysis(self) -> Path:
        return self.path / "analysis"

    @property
    def cache_dir(self) -> Path:
        return self.analysis / "ephys_analysis"

    @property
    def name(self) -> str:
        return f"block_{self.block}"

    def one(self, pattern: str, under: Path | None = None) -> Path:
        """Exactly one file or folder matching ``pattern`` (glob) under the block, else an error."""
        hits = sorted((under or self.path).glob(pattern))
        if len(hits) != 1:
            raise AnalysisError(f"{self.name}: expected one '{pattern}', found {len(hits)}")
        return hits[0]

    def record_node(self) -> Path:
        return self.one("oe_files/*/Record Node *")

    @property
    def sync_csv(self) -> Path:
        return self.analysis / "final_sync_df.csv"

    @property
    def saccade_csv(self) -> Path:
        return self.analysis / "saccades" / "saccade_events.csv"

    @property
    def arena(self) -> Path:
        return self.path / "arena_videos"


def blocks_from_config(cfg: dict) -> list[Block]:
    """``blocks: {date: [block ids]}`` -> [Block], in the config's order."""
    root = Path(cfg["experiments_root"]).expanduser()
    out = []
    for date, ids in cfg["blocks"].items():
        for b in ids:
            out.append(Block(root, cfg["animal"], str(date), f"{int(b):03d}" if str(b).isdigit() else str(b)))
    if not out:
        raise AnalysisError("config lists no blocks")
    return out


def results_root(cfg: dict) -> Path:
    r = cfg.get("results_root")
    if r:
        return Path(r).expanduser()
    return Path(cfg["experiments_root"]).expanduser() / cfg["animal"] / "_analysis" / "ephys_analysis"


def run_dir(cfg: dict, analysis: str, tag: str, date: str | None = None) -> Path:
    """``<results_root>/<analysis>/<YYYY-MM-DD>_<tag>``; refuses one that exists."""
    date = date or _dt.date.today().isoformat()
    d = results_root(cfg) / analysis / f"{date}_{tag}"
    if d.exists():
        raise AnalysisError(f"{d} exists; runs are never overwritten (pick another --tag)")
    return d
