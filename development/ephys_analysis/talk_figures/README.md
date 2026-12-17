# talk_figures (progress report, 2026-12-07)

These are the scripts behind the figures and clips of the 2026-12-07 progress report, kept as
they ran. `docs/progress_report_2026-12-07.md` maps each figure to its script and command.
The scripts recovered from 2026-12-06 are in `recovered_2026-12-06/`.

For new work, use the package:

- figures: `python -m eye_tracking_system_tools.ephys_analysis --config configs/ephys_analysis_PV_210.yaml`
  (see `docs/ephys_analysis.md`; the same config with `--tag progress_report_2026-12-07` reproduces the report);
- videos: `eye_tracking_system_tools.ephys_analysis.video.event_clips` and `.strike_montage`.
