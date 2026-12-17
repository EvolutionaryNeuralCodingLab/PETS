"""Curated units of a published spike sort, per block (see ``eye_tracking_system_tools.ephys``).

A curated day sort is split back into each block as
``<block>/oe_files/<session>/Record Node */spikeSorting/<tag>/`` holding ``spike_times.npy``
(block sample = Open Ephys sample counted from the recording's first sample, the same origin as
the ms axis x 20), ``spike_clusters.npy``, ``cluster_group.tsv`` (Phy labels) and
``spikes_in_artifact.npy`` (spikes inside marked LED / jolt stretches).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .blocks import AnalysisError, Block


def sort_dir(block: Block, tag: str) -> Path | None:
    hits = sorted(block.path.glob(f"oe_files/*/Record Node */spikeSorting/{tag}"))
    if len(hits) > 1:
        raise AnalysisError(f"{block.name}: {len(hits)} sorts tagged {tag}")
    return hits[0] if hits else None


def cluster_labels(d: Path) -> dict[int, str]:
    lines = (d / "cluster_group.tsv").read_text().split("\n")[1:]
    return {int(k): v for k, v in (l.split("\t") for l in lines if l.strip())}


def pooled_spike_samples(block: Block, tag: str, labels=("mua",), drop_artifact: bool = True):
    """Sorted block-sample times of every spike of every unit whose Phy label is in ``labels``,
    pooled; None when the block has no sort with that tag. Also returns the unit ids."""
    d = sort_dir(block, tag)
    if d is None:
        return None, []
    st = np.load(d / "spike_times.npy").ravel()
    sc = np.load(d / "spike_clusters.npy").ravel()
    keep = np.ones(len(st), bool)
    if drop_artifact and (d / "spikes_in_artifact.npy").exists():
        keep &= ~np.load(d / "spikes_in_artifact.npy").ravel().astype(bool)
    units = sorted(k for k, v in cluster_labels(d).items() if v in set(labels))
    return np.sort(st[np.isin(sc, units) & keep]).astype(float), units
