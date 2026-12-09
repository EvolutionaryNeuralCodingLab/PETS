"""Command line for the batch steps: python -m eye_tracking_system_tools.preprocessing.batch <step> ..."""
import importlib
import sys

STEPS = {
    # eye / arena / Open Ephys sync, in the order they run
    "oe_parse": "parse Open Ephys events with one verified TTL line map",
    "brightness": "eye-brightness vectors (automatic ROI)",
    "pick_jitter_rois": "pick jitter ROIs for many blocks in one sitting (Mac, opens a window)",
    "jitter": "jitter reports, in parallel",
    "autosync": "automatic eye sync + DLC + jitter correction (the Sync tab's steps 2-5)",
    "rerun_from_dlc": "one eye of one block again from its DLC csv (new cutoff or model), nothing lost",
    # spike sorting
    "oe_to_kilosort_bin": "Open Ephys .continuous -> Kilosort binary",
    "run_kilosort4": "Kilosort 4 with the lab's saved GUI settings",
    "mark_artifacts": "mark TTL and movement artifact stretches on a sort",
    "ks_pipeline": "per-block sort: binary -> Kilosort -> artifacts -> copy to the block",
    "day_sort": "one sort per day: join, Phy columns, split back to blocks",
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") or sys.argv[1] not in STEPS:
        print(__doc__.strip() + "\n\nsteps:")
        for k, v in STEPS.items():
            print(f"  {k:20s} {v}")
        return 0 if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") else 2
    step = sys.argv[1]
    sys.argv = [f"batch {step}"] + sys.argv[2:]
    mod = importlib.import_module(f"{__package__}.{step}")
    r = mod.main()
    return r if isinstance(r, int) else 0


if __name__ == "__main__":
    sys.exit(main())
