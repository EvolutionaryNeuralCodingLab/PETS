"""
Average LFP traces aligned to detected saccades (left, right, and pooled).

Example:
    python pipelines/saccade_lfp_average/plot_saccade_lfp_average.py \\
        --experiment-path D:/data/experiments \\
        --animal PV_106 \\
        --blocks 015 016 \\
        --electrodes 1 2 3 \\
        --query "behavior == 'quiet'" \\
        --out _out/PV_106_saccade_lfp.pdf

GUI:
    python pipelines/saccade_lfp_average/saccade_lfp_gui.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from saccade_lfp_core import (  # noqa: E402
    TRACE_GROUPS,
    PlotConfig,
    export_figures,
    parse_electrodes,
    normalize_block_numbers,
    resolve_export_paths,
    run_pipeline,
)


class StderrLog:
    def info(self, msg: str) -> None:
        print(msg, file=sys.stderr)

    def warn(self, msg: str) -> None:
        print(f"WARN: {msg}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot average LFP aligned to saccades (L, R, and pooled)."
    )
    parser.add_argument(
        "--experiment-path",
        type=Path,
        required=True,
        help="Parent folder containing {animal}/{date}/block_xxx/ trees.",
    )
    parser.add_argument("--animal", required=True, help="Animal folder name, e.g. PV_106.")
    parser.add_argument(
        "--blocks",
        nargs="+",
        required=True,
        help="Block numbers to include, e.g. 015 016.",
    )
    parser.add_argument(
        "--electrodes",
        nargs="+",
        default=["all"],
        help="Headstage channels: numbers, ranges (1-8) or 'all' (default).",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Optional pandas query on the saccade table, e.g. \"behavior == 'quiet'\".",
    )
    parser.add_argument(
        "--half-window-ms",
        type=float,
        default=500.0,
        help="Half window around saccade onset (default 500 -> 1000 ms total).",
    )
    parser.add_argument(
        "--saccade-threshold",
        type=float,
        default=2.0,
        help="Automatic saccade threshold as median + k * std on pupil speed.",
    )
    parser.add_argument(
        "--min-saccade-frames",
        type=int,
        default=1,
        help="Minimum contiguous high-speed frames to count as a saccade.",
    )
    parser.add_argument(
        "--analysis-folder",
        type=Path,
        default=None,
        help="Analysis output root; with --plot-label saves under {folder}/{date}/.",
    )
    parser.add_argument(
        "--plot-label",
        default=None,
        help="Label appended to auto-generated PDF filenames.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PDF path (overrides --analysis-folder auto naming).",
    )
    parser.add_argument(
        "--legend-out",
        type=Path,
        default=None,
        help="Optional separate legend PDF.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--figsize", type=float, nargs=2, default=(2.4, 1.8),
                        help="Size of one panel (width height, inches).")
    parser.add_argument(
        "--ep-noise-std-k",
        type=float,
        default=0.0,
        help="Drop trials with snippet std > k × median(trial std); 0 = off.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Max saccades per OERecording.get_data call.",
    )
    parser.add_argument(
        "--detection-mode",
        choices=("table", "velocity", "legacy"),
        default="table",
        help="Saccade source: table (analysis/saccades/saccade_events.csv from the "
        "preprocessing GUI, default), velocity (median+k×std) or legacy (speed_r threshold).",
    )
    parser.add_argument("--lfp-rate-hz", type=float, default=1000.0,
                        help="Low-pass and decimate trials to this rate (0 = raw).")
    parser.add_argument("--baseline-ms", type=float, nargs=2, default=(-300.0, -100.0),
                        help="Per-trial baseline window subtracted before averaging.")
    parser.add_argument("--no-baseline", action="store_true", help="Do not subtract a baseline.")
    parser.add_argument("--min-conj-deg", type=float, default=1.0,
                        help="Table mode: min |delta_phi| in both eyes to call a pair (dis)conjugate.")
    parser.add_argument("--n-cols", type=int, default=0, help="Panel columns (0 = auto).")
    parser.add_argument("--share-y", action="store_true", help="Same y range on all panels.")
    parser.add_argument("--traces", nargs="+", default=None,
                        help="Trace groups to draw: " + ", ".join(k for k, _, _ in TRACE_GROUPS))
    parser.add_argument(
        "--eye-data-source",
        choices=("auto", "eye_data_csv", "le_re_df"),
        default="auto",
        help="Eye CSV resolution: auto prefers left/right_eye_data.csv.",
    )
    parser.add_argument(
        "--legacy-speed-threshold",
        type=float,
        default=2.0,
        help="Legacy mode: speed_r threshold for saccade onset.",
    )
    parser.add_argument(
        "--legacy-sync-diff-ms",
        type=float,
        default=680.0,
        help="Legacy mode: max |L_on − R_on| (ms) to count as synced pair.",
    )
    parser.add_argument(
        "--legacy-magnitude-calib",
        type=float,
        default=1.0,
        help="Legacy mode: multiplier on integrated speed (magnitude).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = PlotConfig(
        experiment_path=args.experiment_path,
        animal=args.animal,
        blocks=normalize_block_numbers(args.blocks),
        electrodes=[] if " ".join(args.electrodes).strip().lower() == "all"
        else parse_electrodes(",".join(args.electrodes)),
        query=args.query,
        half_window_ms=args.half_window_ms,
        saccade_threshold=args.saccade_threshold,
        min_saccade_frames=args.min_saccade_frames,
        batch_size=args.batch_size,
        dpi=args.dpi,
        figsize=tuple(args.figsize),
        ep_noise_std_k=args.ep_noise_std_k,
        lfp_rate_hz=args.lfp_rate_hz,
        baseline_ms=None if args.no_baseline else tuple(args.baseline_ms),
        min_conj_deg=args.min_conj_deg,
        n_cols=args.n_cols,
        share_y=args.share_y,
        visible_eyes=frozenset(args.traces) if args.traces else frozenset(k for k, _, _ in TRACE_GROUPS),
        detection_mode=args.detection_mode,
        eye_data_source=args.eye_data_source,
        legacy_speed_threshold=args.legacy_speed_threshold,
        legacy_sync_diff_ms=args.legacy_sync_diff_ms,
        legacy_magnitude_calib=args.legacy_magnitude_calib,
    )

    block_labels = [f"{b:03d}" for b in config.blocks]
    log = StderrLog()
    try:
        result = run_pipeline(config, log)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.out is not None:
        out_path = args.out
        legend_path = args.legend_out
    elif args.analysis_folder is not None:
        resolved = resolve_export_paths(
            args.analysis_folder,
            args.animal,
            block_labels,
            plot_label=args.plot_label,
        )
        out_path = resolved.main_path
        legend_path = args.legend_out or resolved.legend_path
        if resolved.collision_warning:
            log.warn(resolved.collision_warning)
    else:
        tag = f"_{args.plot_label}" if args.plot_label else ""
        out_path = Path(f"saccade_lfp_{args.animal}{tag}.pdf")
        legend_path = args.legend_out

    export_figures(result, out_path, legend_path)
    print(f"Saved figure to {out_path}")
    if legend_path:
        print(f"Saved legend to {legend_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
