"""Event tables → paper figures (plot bundles), and the two command-line runs.

Kept apart from ``pipeline`` so that reading blocks into event tables needs no
figure code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eye_tracking_system_tools.analysis.block_registry import load_registry
from eye_tracking_system_tools.analysis.export_meta import load_params_yaml, write_pickle_with_meta
from eye_tracking_system_tools.analysis.pipeline import (
    EventTables,
    build_event_tables,
    event_tables_from_saccade_angles_pickle,
)


def run_figure_exports(
    tables: EventTables,
    out_dir: Path,
    *,
    figures: list[str] | None = None,
    include_archived_2f: bool = False,
) -> dict[str, Path]:
    """Export requested figures as self-contained plot bundles under ``out_dir``."""
    from eye_tracking_system_tools.analysis.figure_catalog import run_figure

    out_dir = Path(out_dir)
    metadata_dir = out_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(figures or ["2c", "2d", "2e", "2f", "2g", "2h", "2i", "2j"])
    written: dict[str, Path] = {}

    events_pkl = metadata_dir / "event_tables.pkl"
    write_pickle_with_meta(
        {
            "all_saccades": tables.all_saccades,
            "synced": tables.synced,
            "non_synced": tables.non_synced,
        },
        events_pkl,
        meta={
            "csv_choices": tables.csv_meta,
            "params": tables.params,
            "n_all": int(len(tables.all_saccades)),
            "n_synced_rows": int(len(tables.synced)),
            "n_non_synced": int(len(tables.non_synced)),
        },
        entrypoint="eye_tracking_system_tools.analysis.pipeline.build_event_tables",
    )
    written["event_tables"] = events_pkl

    id_map = {
        "2c": "2c_2d",
        "2d": "2c_2d",
        "2c_2d": "2c_2d",
        "s3": "s3",
    }
    fig_ids: list[str] = []
    for token in sorted(wanted):
        mapped = id_map.get(token, token)
        if mapped not in fig_ids:
            fig_ids.append(mapped)

    for fig_id in fig_ids:
        kwargs: dict[str, Any] = {}
        if fig_id == "2f" and include_archived_2f:
            # Runner falls back when traces are missing; drop traces to force archive.
            pass
        try:
            written[fig_id] = run_figure(fig_id, tables, out_dir, show=False, **kwargs)
        except KeyError:
            print(f"[run_figure_exports] skip unknown figure {fig_id!r}")
    written["_run_dir"] = out_dir
    written["_metadata_dir"] = metadata_dir
    return written


def run_from_registry(
    registry_path: Path,
    params_path: Path,
    out_dir: Path,
    *,
    figures: list[str] | None = None,
) -> dict[str, Path]:
    specs = load_registry(registry_path)
    params = load_params_yaml(params_path)
    tables = build_event_tables(specs, params=params)
    return run_figure_exports(tables, out_dir, figures=figures)


def run_from_event_pickle(
    event_pickle: Path,
    params_path: Path,
    out_dir: Path,
    *,
    figures: list[str] | None = None,
) -> dict[str, Path]:
    """Export figures from a frozen event pickle (paper event set)."""
    params = load_params_yaml(params_path)
    tables = event_tables_from_saccade_angles_pickle(event_pickle, params=params)
    wanted = list(figures) if figures is not None else [
        "2c", "2d", "2e", "2f", "2g", "2h", "2i", "2j"
    ]
    return run_figure_exports(
        tables,
        out_dir,
        figures=wanted,
        include_archived_2f=True,
    )
